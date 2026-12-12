"""Interactive Web-Mercator station map with basemap tiles, box select, pan & zoom."""

from __future__ import annotations

import math
import weakref
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
from PySide6 import QtCore as Qc
from PySide6 import QtGui as Qg
from PySide6 import QtWidgets as Qw

from normet.viz import style as S

from . import _basemap
from ._widgets import _canvas_class, adaptive_layout, cfg, hbox, vbox
from .theme import apply_figure_theme, theme_manager

PICK_PX, PAD_FRAC, PAD_MIN, ZOOM_STEP, MIN_SPAN, TILE_DELAY_MS = 10.0, 0.04, 0.15, 1.5, 0.004, 350


class StationMap(Qw.QWidget):
    """Interactive map of searched stations; mirrors selection with the station table."""

    selectionChanged = Qc.Signal(list)

    def __init__(self, parent: Qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(180)
        self.figure = Figure(figsize=(5.0, 3.0), dpi=100)
        adaptive_layout(self.figure)
        self.ax = self.figure.add_subplot(111)
        self._frame: pd.DataFrame | None = None
        self._keys, self._xy, self._labels, self._selected = (
            np.zeros(0, dtype=np.int64),
            np.zeros((0, 2), dtype=float),
            [],
            [],
        )
        self._bbox_ll = self._fit_limits = self._extent = self._press = self._pan_from = (
            self._hovered
        ) = self._band = None
        self._bm_token, self._pan_mode = 0, False

        self._bg = self.ax.imshow(
            np.zeros((1, 1, 3), dtype=np.uint8),
            extent=(0.0, 1.0, 0.0, 1.0),
            interpolation="bilinear",
            zorder=0,
        )
        self._bg.set_visible(False)
        self._credit = self.ax.text(
            0.995,
            0.004,
            "",
            transform=self.ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6,
            color="#333333",
            zorder=6,
            visible=False,
        )
        self._credit.set_url("https://www.openstreetmap.org/copyright")
        self._points = self.ax.scatter(
            np.zeros(0),
            np.zeros(0),
            s=20,
            c=S.NEUTRAL,
            alpha=0.9,
            edgecolors="#ffffff",
            linewidths=0.6,
            zorder=2,
        )
        self._mark = self.ax.scatter(
            np.zeros(0),
            np.zeros(0),
            s=120,
            facecolors="none",
            edgecolors=S.MODELLED,
            linewidths=1.6,
            zorder=3,
        )
        self._tip = self.ax.annotate(
            "",
            xy=(0.0, 0.0),
            xytext=(9, 10),
            textcoords="offset points",
            fontsize=8,
            color=S.INK,
            zorder=5,
            visible=False,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "#ffffff",
                "edgecolor": "#cccccc",
                "linewidth": 0.6,
            },
        )
        self._empty = self.ax.text(
            0.5,
            0.5,
            "Find stations to plot them here.",
            transform=self.ax.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            color="#333333",
        )
        self.ax.grid(True, color="#e5e5ea", linewidth=0.6, zorder=0)
        self.ax.margins(PAD_FRAC)
        self.ax.set_xlabel("Longitude", fontsize=8)
        self.ax.set_ylabel("Latitude", fontsize=8)
        self.ax.yaxis.set_major_formatter(FuncFormatter(self._lat_label))
        self.ax.tick_params(labelsize=7)
        self._show_empty(True)

        self.canvas = cfg(
            _canvas_class()(self.figure),
            cursor=Qc.Qt.CursorShape.CrossCursor,
            focus_policy=Qc.Qt.FocusPolicy.ClickFocus,
            tool_tip="Click a station to select it · drag a box to select several ·\n⌘/Ctrl-click to add or remove one · double-click to zoom to it ·\nwheel to zoom · middle-drag (or ✋) to pan · right-click for more.",
        )
        vbox(self._controls(), (self.canvas, 1), margins=(0, 0, 0, 0), spacing=2, parent=self)
        for ev, fn in (
            ("button_press_event", self._pressed),
            ("button_release_event", self._released),
            ("motion_notify_event", self._moved),
            ("scroll_event", self._scrolled),
            ("key_press_event", self._key),
            ("figure_leave_event", lambda _e: self._tip_off()),
        ):
            self.canvas.mpl_connect(ev, fn)

        from .uilang import figure_texts

        figure_texts(self.figure)
        apply_figure_theme(self.figure, theme_manager().dark)
        theme_manager().themeChanged.connect(self._retheme)
        self._follow_language()
        self._update_info()
        self.canvas.draw_idle()

    def _lat_label(self, v: float, _pos: Any) -> str:
        step = abs(self.ax.get_ylim()[1] - self.ax.get_ylim()[0]) / 5.0
        dec = 0 if step >= 1.0 else int(min(5, math.ceil(-math.log10(step))))
        return f"{float(_basemap.inverse_mercator(v)):.{dec}f}"

    def _controls(self) -> Qw.QWidget:
        self.base_combo = cfg(
            Qw.QComboBox(),
            tool_tip="The map under the stations: OpenStreetMap's standard detail, Esri's\nmuted light canvas, or satellite imagery. All three need no key; the\nattribution under the map is theirs.",
        )
        self.base_combo.addItems(list(_basemap.PROVIDERS))
        cfg(
            self.base_combo,
            current_text=_basemap.DEFAULT_DARK if theme_manager().dark else _basemap.DEFAULT_LIGHT,
            on={"currentTextChanged": lambda _t: self._schedule_tiles(False)},
        )
        btns = [
            cfg(Qw.QToolButton(), text=t, tool_tip=tip, on={"clicked": slot})
            for t, tip, slot in (
                (
                    "−",
                    "Zoom out (−), about the middle of the map",
                    lambda: self._zoom(1 / ZOOM_STEP),
                ),
                ("+", "Zoom in (+)", lambda: self._zoom(ZOOM_STEP)),
                ("Fit map", "Fit the stations back in view (0)", self._fit_view),
            )
        ]
        self.pan_btn = cfg(
            Qw.QToolButton(),
            text="✋",
            checkable=True,
            tool_tip="Pan the map: drags move it instead of selecting.\nA middle-button drag pans without it.",
            on={"toggled": self._set_pan},
        )
        self.clear_btn = cfg(
            Qw.QToolButton(),
            text="Deselect",
            tool_tip="Empty the selection (Esc).",
            enabled=False,
            on={"clicked": lambda: self.selectionChanged.emit([])},
        )
        self.info = cfg(Qw.QLabel(""), style_sheet="color: palette(placeholder-text);")
        return hbox(
            Qw.QLabel("Basemap"),
            self.base_combo,
            *btns,
            self.pan_btn,
            self.clear_btn,
            None,
            self.info,
            margins=(0, 0, 0, 0),
            spacing=4,
            wrap=True,
        )

    def _set_pan(self, on: bool) -> None:
        self._pan_mode = on
        self.canvas.setCursor(
            Qc.Qt.CursorShape.OpenHandCursor if on else Qc.Qt.CursorShape.CrossCursor
        )

    def _clear_points(self) -> None:
        self._points.set_offsets(np.zeros((0, 2)))
        self._update_info()
        self._show_empty(True)
        self.canvas.draw_idle()

    def set_stations(self, df: pd.DataFrame | None) -> None:
        """Plot stations from *df* (with ``lat``/``lon``) or clear if None/empty."""
        self._frame, self._selected, self._hovered = df, [], None
        self._mark.set_offsets(np.zeros((0, 2)))
        self._tip_off()
        if df is None or df.empty:
            self._keys, self._xy, self._labels, self._bbox_ll, self._fit_limits = (
                np.zeros(0, dtype=np.int64),
                np.zeros((0, 2), dtype=float),
                [],
                None,
                None,
            )
            self._clear_points()
            return
        coords = df[["lon", "lat"]].apply(pd.to_numeric, errors="coerce")
        ok = coords.notna().all(axis=1).to_numpy()
        self._ll = ll = coords.to_numpy(dtype=float)[ok]
        self._xy = (
            np.column_stack([ll[:, 0], _basemap.mercator(ll[:, 1])])
            if len(ll)
            else np.zeros((0, 2))
        )
        self._keys = df.index.to_numpy()[ok].astype(np.int64)
        self._labels = [
            f"{s} ({c})" if c else str(s)
            for s, c in zip(df.loc[ok, "site"], df.loc[ok, "code"], strict=True)
        ]
        if not len(self._xy):
            self._clear_points()
            return
        self._points.set_offsets(self._xy)
        lo, la = ll[:, 0], ll[:, 1]
        px, py = (
            max(PAD_FRAC * float(np.ptp(lo)), PAD_MIN),
            max(PAD_FRAC * float(np.ptp(la)), PAD_MIN),
        )
        self._bbox_ll = (
            float(lo.min()) - px,
            float(lo.max()) + px,
            float(la.min()) - py,
            float(la.max()) + py,
        )
        self._fit()
        self._update_info()
        self._show_empty(False)
        self._bg.set_visible(False)
        self._credit.set_visible(False)
        self.canvas.draw_idle()
        self._schedule_tiles(True)

    def highlight(self, keys: list[int] | None) -> None:
        """Highlight station markers matching *keys*."""
        self._selected = [int(k) for k in (keys or [])]
        hit = (
            np.isin(self._keys, self._selected)
            if self._selected and len(self._xy)
            else np.zeros(0, dtype=bool)
        )
        self._mark.set_offsets(self._xy[hit] if hit.any() else np.zeros((0, 2)))
        self._update_info()
        self.canvas.draw_idle()

    def _fit(self) -> None:
        if self._bbox_ll is None or not len(self._xy):
            return
        x0, x1, lat0, lat1 = self._bbox_ll
        if lat1 == lat0:
            lat0, lat1 = lat0 - PAD_MIN, lat1 + PAD_MIN
        y0, y1 = float(_basemap.mercator(lat0)), float(_basemap.mercator(lat1))
        self._fit_limits = (x0, x1, y0, y1)
        self.ax.set_aspect("equal", adjustable="datalim")
        self.ax.dataLim.set_points(np.array([[x0, y0], [x1, y1]]))
        self.ax.set_autoscalex_on(True)
        self.ax.set_autoscaley_on(True)
        self.ax.autoscale_view()
        self.canvas.draw_idle()

    def _zoom(self, factor: float, at_px: tuple[float, float] | None = None) -> None:
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        sx, sy = (x1 - x0) / factor, (y1 - y0) / factor
        if sx < MIN_SPAN or sx > 360.0:
            return
        if at_px is None:
            cx, cy, fx, fy = (x0 + x1) / 2.0, (y0 + y1) / 2.0, 0.5, 0.5
        else:
            cx, cy = self.ax.transData.inverted().transform(at_px)
            fx, fy = (cx - x0) / (x1 - x0), (cy - y0) / (y1 - y0)
        self.ax.set_xlim(cx - fx * sx, cx + (1.0 - fx) * sx)
        self.ax.set_ylim(cy - fy * sy, cy + (1.0 - fy) * sy)
        self._view_changed()

    def _scrolled(self, event: Any) -> None:
        if len(self._xy) and event.inaxes is self.ax and event.step:
            self._zoom(ZOOM_STEP**event.step, (float(event.x), float(event.y)))

    def _view_changed(self) -> None:
        if self._extent is not None:
            x0, x1 = self.ax.get_xlim()
            y0, y1 = self.ax.get_ylim()
            ex0, ex1, ey0, ey1 = self._extent
            if x0 < ex0 or x1 > ex1 or y0 < ey0 or y1 > ey1:
                self._bg.set_visible(False)
                self._credit.set_visible(False)
        self.canvas.draw_idle()
        self._schedule_tiles(False)

    def _visible_bbox(self) -> tuple[float, float, float, float]:
        box = self.ax.get_window_extent()
        (x0, y0), (x1, y1) = self.ax.transData.inverted().transform(
            [(box.x0, box.y0), (box.x1, box.y1)]
        )
        return (
            float(min(x0, x1)),
            float(max(x0, x1)),
            float(_basemap.inverse_mercator(min(y0, y1))),
            float(_basemap.inverse_mercator(max(y0, y1))),
        )

    def _schedule_tiles(self, fit: bool) -> None:
        self._bm_token += 1
        token = self._bm_token
        Qc.QTimer.singleShot(TILE_DELAY_MS, self, lambda: self._load_basemap(fit, token))

    def _load_basemap(self, fit: bool = True, token: int | None = None) -> None:
        token = self._bm_token if token is None else token
        if not len(self._xy):
            return
        box, provider = self.ax.get_window_extent(), self.base_combo.currentText()
        if (
            bbox := self._bbox_ll if fit or self._bbox_ll is None else self._visible_bbox()
        ) is None:
            return
        mosaic = _basemap.tile_mosaic(
            *bbox, width_px=max(box.width, 200), height_px=max(box.height, 120), provider=provider
        )
        if token != self._bm_token:
            return
        if mosaic is None:
            self._bg.set_visible(False)
            self._credit.set_visible(False)
            self.canvas.draw_idle()
            return
        image, extent = mosaic
        self._extent = extent
        self._bg.set_data(image)
        self._bg.set_extent(extent)
        self._bg.set_visible(True)
        self._credit.set_text(_basemap.PROVIDERS[provider]["credit"])
        self._credit.set_visible(True)
        if fit:
            self._view_inside(extent)
        self.canvas.draw_idle()

    def _view_inside(self, extent: tuple[float, float, float, float]) -> None:
        x0, x1, y0, y1 = extent
        w, h, box = x1 - x0, y1 - y0, self.ax.get_window_extent()
        panel = box.width / box.height if box.height > 0 else 1.0
        sx, sy = (w, w / panel) if w / h < panel else (h * panel, h)
        cx, cy = (
            float(np.clip(float(np.mean(self._xy[:, 0])), x0 + sx / 2, x1 - sx / 2)),
            float(np.clip(float(np.mean(self._xy[:, 1])), y0 + sy / 2, y1 - sy / 2)),
        )
        self.ax.set_xlim(cx - sx / 2, cx + sx / 2)
        self.ax.set_ylim(cy - sy / 2, cy + sy / 2)

    def _update_info(self) -> None:
        total = len(self._keys) if hasattr(self, "_keys") else 0
        self.info.setText(
            f"{total} stations"
            + (f" · {len(self._selected)} selected" if self._selected else " · none selected")
            if total
            else ""
        )
        self.clear_btn.setEnabled(bool(self._selected))

    def _show_empty(self, empty: bool) -> None:
        self._empty.set_visible(empty)
        self._mark.set_visible(not empty)
        if empty:
            self._bg.set_visible(False)
            self._credit.set_visible(False)
            self.ax.set_axis_off()
        else:
            self.ax.set_axis_on()

    def _over_axes(self, event: Any) -> bool:
        return event.inaxes is self.ax and event.xdata is not None

    def _nearest(self, event: Any) -> int | None:
        if not len(self._xy) or event.x is None or event.y is None:
            return None
        here = self.ax.transData.transform(self._xy)
        d = np.hypot(here[:, 0] - event.x, here[:, 1] - event.y)
        i = int(np.argmin(d))
        return i if d[i] <= PICK_PX else None

    def _in_box(self, x0: float, x1: float, y0: float, y1: float) -> list[int]:
        inside = (
            (self._xy[:, 0] >= min(x0, x1))
            & (self._xy[:, 0] <= max(x0, x1))
            & (self._xy[:, 1] >= min(y0, y1))
            & (self._xy[:, 1] <= max(y0, y1))
        )
        return [int(k) for k in self._keys[inside]]

    def _pressed(self, event: Any) -> None:
        btn = getattr(event, "button", None)
        if btn == 3 and self._over_axes(event):
            self._context(event)
            return
        if btn == 2 and self._over_axes(event):
            self._pan_from = (event.x, event.y)
            self.canvas.setCursor(Qc.Qt.CursorShape.ClosedHandCursor)
            return
        if btn != 1 or not self._over_axes(event):
            self._press = None
            return
        if getattr(event, "dblclick", False):
            if (i := self._nearest(event)) is not None:
                self.zoom_to(int(self._keys[i]))
            return
        self._press = (event.x, event.y)
        if self._pan_mode:
            self._pan_from = (event.x, event.y)
            self.canvas.setCursor(Qc.Qt.CursorShape.ClosedHandCursor)
            return
        self._band = self.ax.add_artist(
            Rectangle(
                (event.xdata, event.ydata),
                0,
                0,
                facecolor=S.MODELLED,
                alpha=0.12,
                edgecolor=S.MODELLED,
                lw=1.0,
                ls="--",
                zorder=4,
            )
        )
        self._band.set_visible(False)

    def _moved(self, event: Any) -> None:
        if self._pan_from is not None and event.x is not None:
            self._pan(event)
            return
        if (
            self._press is not None
            and self._band is not None
            and (abs(event.x - self._press[0]) > 3 or abs(event.y - self._press[1]) > 3)
        ):
            x0, y0 = self.ax.transData.inverted().transform(self._press)
            self._band.set_xy((x0, y0))
            self._band.set_width(event.xdata - x0)
            self._band.set_height(event.ydata - y0)
            self._band.set_visible(True)
            self.info.setText(f"{len(self._in_box(x0, y0, event.xdata, event.ydata))} in the box")
            self.canvas.draw_idle()
            return
        i = self._nearest(event) if self._over_axes(event) else None
        if i == self._hovered:
            return
        self._hovered = i
        if i is None:
            self._tip_off()
            return
        self._tip.xy = (float(self._xy[i, 0]), float(self._xy[i, 1]))
        self._tip.set_text(self._labels[i])
        box = self.ax.get_window_extent()
        near_right = event.x is not None and event.x > box.x0 + box.width * 0.65
        self._tip.set_horizontalalignment("right" if near_right else "left")
        self._tip.set_position((-9 if near_right else 9, 10))
        self._tip.set_visible(True)
        if not self._pan_mode:
            self.canvas.setCursor(Qc.Qt.CursorShape.PointingHandCursor)
        self.canvas.draw_idle()

    def _pan(self, event: Any) -> None:
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        box = self.ax.get_window_extent()
        dx, dy = (
            (event.x - self._pan_from[0]) * (x1 - x0) / max(box.width, 1),
            (event.y - self._pan_from[1]) * (y1 - y0) / max(box.height, 1),
        )
        self._pan_from = (event.x, event.y)
        self.ax.set_xlim(x0 - dx, x1 - dx)
        self.ax.set_ylim(y0 - dy, y1 - dy)
        self.canvas.draw_idle()

    def _released(self, event: Any) -> None:
        press, self._press = self._press, None
        if self._pan_from is not None:
            self._pan_from = None
            self.canvas.setCursor(
                Qc.Qt.CursorShape.OpenHandCursor
                if self._pan_mode
                else Qc.Qt.CursorShape.CrossCursor
            )
            self._view_changed()
            return
        if press is None or getattr(event, "button", None) != 1 or (band := self._band) is None:
            return
        self._band = None
        band.remove()
        additive = self._additive()
        if abs(event.x - press[0]) > 3 or abs(event.y - press[1]) > 3:
            x0, y0 = self.ax.transData.inverted().transform(press)
            picked = self._in_box(x0, event.xdata, y0, event.ydata)
            self.selectionChanged.emit(
                sorted(set(self._selected) | set(picked)) if additive else picked
            )
            return
        if (i := self._nearest(event)) is None:
            if not additive:
                self.selectionChanged.emit([])
            return
        key = int(self._keys[i])
        self.selectionChanged.emit(
            sorted(
                ([k for k in self._selected if k != key] + ([] if key in self._selected else [key]))
                if additive
                else [key]
            )
        )

    def _key(self, event: Any) -> None:
        key = str(getattr(event, "key", "") or "").lower()
        if key == "escape":
            self.selectionChanged.emit([])
        elif key in ("+", "="):
            self._zoom(ZOOM_STEP)
        elif key == "-":
            self._zoom(1 / ZOOM_STEP)
        elif key in ("0", "f", "home"):
            self._fit_view()

    def _fit_view(self) -> None:
        self._fit()
        self._schedule_tiles(True)

    def zoom_to(self, key: int, span: float = 0.05) -> None:
        """Centre the map on station *key*."""
        hit = np.flatnonzero(self._keys == key)
        if not hit.size:
            return
        cx, cy = (float(v) for v in self._xy[hit[0]])
        box = self.ax.get_window_extent()
        sx = max(float(span), MIN_SPAN)
        sy = sx * max(box.height, 1) / max(box.width, 1)
        self.ax.set_xlim(cx - sx / 2, cx + sx / 2)
        self.ax.set_ylim(cy - sy / 2, cy + sy / 2)
        self._view_changed()

    def _select_in_view(self) -> None:
        if keys := self._in_box(*self.ax.get_xlim(), *self.ax.get_ylim()):
            self.selectionChanged.emit(keys)

    def _copy(self, i: int) -> None:
        lat, lon = (float(v) for v in self._ll[i])
        Qw.QApplication.clipboard().setText(f"{self._labels[i]}\t{lat:.5f}\t{lon:.5f}")

    def _context(self, event: Any) -> None:
        menu = Qw.QMenu(self)
        if (i := self._nearest(event)) is not None:
            key = int(self._keys[i])
            for lbl, fn in (
                ("Select only this station", lambda: self.selectionChanged.emit([key])),
                (
                    "Add it to the selection",
                    lambda: self.selectionChanged.emit(sorted(set(self._selected) | {key})),
                ),
                ("Zoom to this station", lambda: self.zoom_to(key)),
                ("Copy name and coordinates", lambda: self._copy(i)),
            ):
                menu.addAction(lbl, fn)
            menu.addSeparator()
        menu.addAction("Select the stations in view", self._select_in_view)
        if self._selected:
            menu.addAction("Clear the selection", lambda: self.selectionChanged.emit([]))
        menu.addAction("Fit the stations", self._fit_view)
        menu.exec(Qg.QCursor.pos())

    def _additive(self) -> bool:
        return bool(
            Qw.QApplication.keyboardModifiers()
            & (Qc.Qt.KeyboardModifier.ControlModifier | Qc.Qt.KeyboardModifier.MetaModifier)
        )

    def _tip_off(self) -> None:
        if self._hovered is not None or self._tip.get_visible():
            self._hovered = None
            self._tip.set_visible(False)
            if not self._pan_mode:
                self.canvas.setCursor(Qc.Qt.CursorShape.CrossCursor)
            self.canvas.draw_idle()

    def _retheme(self, dark: bool) -> None:
        apply_figure_theme(self.figure, dark)
        self.canvas.draw_idle()

    def _follow_language(self) -> None:
        from . import uilang

        ref = weakref.ref(self)

        def changed(_code: str) -> None:
            if (w := ref()) is not None:
                try:
                    w._relanguage()
                except RuntimeError:
                    pass

        uilang.on_change(changed)

    def _relanguage(self) -> None:
        from .uilang import figure_texts

        figure_texts(self.figure)
        self.canvas.draw_idle()
