"""Themed Matplotlib figure toolbar with print dialog and canvas context menu."""

from __future__ import annotations

from typing import Any

from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from PySide6 import QtCore as Qc
from PySide6 import QtGui as Qg
from PySide6 import QtWidgets as Qw

from ._widgets import cfg
from .theme import light_figure, theme_manager


class ThemedToolbar(NavigationToolbar2QT):
    """Compact theme-tinted Matplotlib toolbar adding 'For print…' and canvas copy/save menu."""

    ICON = 16

    def __init__(self, canvas: Any, parent: Qw.QWidget | None = None) -> None:
        super().__init__(canvas, parent)
        self.print_action = cfg(
            Qg.QAction("For print…", self),
            tool_tip="Lay the figure out at a journal's column width and lettering (Elsevier / Nature / Copernicus / ACS), run preflight checks, and export PDF/SVG/EPS/TIFF/PNG.",
            on={"triggered": lambda: self.export_for_print()},
        )
        label = getattr(self, "locLabel", None)
        where = next(
            (a for a in self.actions() if label is not None and self.widgetForAction(a) is label),
            None,
        )
        if where is not None:
            self.insertSeparator(where)
            self.insertAction(where, self.print_action)
        else:
            self.addSeparator()
            self.addAction(self.print_action)
        if (btn := self.widgetForAction(self.print_action)) is not None:
            btn.setObjectName("printFigureBtn")
        cfg(
            canvas,
            context_menu_policy=Qc.Qt.ContextMenuPolicy.CustomContextMenu,
            on={"customContextMenuRequested": self._canvas_menu},
        )
        self._made_in: tuple[str, ...] | None = None
        theme_manager().themeChanged.connect(self._on_theme_changed)
        self.apply_theme(theme_manager().dark)

    def _render_icon(self, name: str, dark: bool) -> Qg.QIcon:
        from matplotlib import cbook

        try:
            regular = cbook._get_data_path("images", name)
        except Exception:
            return Qg.QIcon()
        tint, icon = Qg.QColor("#F2F2F7" if dark else "#1C1C1E"), Qg.QIcon()
        for path, dpr in (
            (regular, 1.0),
            (regular.with_name(regular.name.replace(".png", "_large.png")), 2.0),
        ):
            if (
                not path.exists()
                or (
                    src := Qg.QImage(str(path)).convertToFormat(Qg.QImage.Format.Format_ARGB32)
                ).isNull()
            ):
                continue
            tinted = Qg.QImage(src.size(), Qg.QImage.Format.Format_ARGB32)
            tinted.fill(Qc.Qt.GlobalColor.transparent)
            p = Qg.QPainter(tinted)
            p.drawImage(0, 0, src)
            p.setCompositionMode(Qg.QPainter.CompositionMode.CompositionMode_SourceIn)
            p.fillRect(tinted.rect(), tint)
            p.end()
            pm = Qg.QPixmap.fromImage(tinted)
            pm.setDevicePixelRatio(dpr)
            icon.addPixmap(pm)
        return icon

    def _icon(self, name: str) -> Qg.QIcon:
        return self._render_icon(name, dark=theme_manager().dark)

    @staticmethod
    def _palette_key() -> tuple[str, ...]:
        pal, r = Qw.QApplication.palette(), Qg.QPalette.ColorRole
        return tuple(pal.color(role).name() for role in (r.Window, r.WindowText, r.Highlight))

    def apply_theme(self, dark: bool) -> None:
        for _, _, image, callback in self.toolitems:
            if image and callback in self._actions:
                self._actions[callback].setIcon(self._render_icon(image + ".png", dark))
        self.setIconSize(Qc.QSize(self.ICON, self.ICON))
        pal = Qw.QApplication.palette()
        g, ink = (
            pal.color(Qg.QPalette.ColorRole.Window),
            pal.color(Qg.QPalette.ColorRole.WindowText),
        )

        def mix(t: float) -> str:
            return Qg.QColor.fromRgbF(
                *(
                    a + (b - a) * t
                    for a, b in zip(
                        (g.redF(), g.greenF(), g.blueF()),
                        (ink.redF(), ink.greenF(), ink.blueF()),
                        strict=True,
                    )
                )
            ).name()

        accent = pal.color(Qg.QPalette.ColorRole.Highlight).name()
        self._made_in = self._palette_key()
        self.setStyleSheet(
            f"QToolBar {{ background: {g.name()}; border: none; padding: 0px 2px; spacing: 0px; }}"
            f"QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 4px; padding: 1px; margin: 0px; }}"
            f"QToolButton:hover {{ background: {mix(0.08)}; }}"
            f"QToolButton:pressed, QToolButton:checked {{ background: {mix(0.15)}; border-color: {accent}; }}"
            f"QToolButton#printFigureBtn {{ background: {mix(0.06)}; border: 1px solid {mix(0.16)}; border-radius: 5px; padding: 2px 8px; margin: 0px 3px; font-weight: 600; font-size: 11px; color: {ink.name()}; }}"
            f"QToolButton#printFigureBtn:hover {{ background: {mix(0.13)}; border-color: {mix(0.28)}; }}"
            f"QToolBar::separator {{ width: 1px; background: {mix(0.18)}; margin: 3px 3px; }}"
            f"QLabel {{ color: {mix(0.45)}; font-size: 11px; padding-right: 4px; }}"
        )

    def _on_theme_changed(self, dark: bool) -> None:
        try:
            self.apply_theme(dark)
        except (RuntimeError, AttributeError):
            pass

    def changeEvent(self, event: Any) -> None:  # noqa: N802
        super().changeEvent(event)
        if (
            event.type() == Qc.QEvent.Type.PaletteChange
            and self._made_in is not None
            and self._palette_key() != self._made_in
        ):
            self.apply_theme(theme_manager().dark)

    def export_for_print(self) -> None:
        from .printview import PrintDialog

        PrintDialog(self.canvas, self.window()).exec()

    def _canvas_menu(self, pos: Any) -> None:
        menu = Qw.QMenu(self.canvas)
        menu.addAction("Copy image", lambda: self.copy_figure())
        menu.addAction("Save image…", lambda: self.save_figure())
        menu.addSeparator()
        menu.addAction("For print…", lambda: self.export_for_print())
        menu.exec(self.canvas.mapToGlobal(pos))

    def copy_figure(self) -> None:
        """Copy the figure as a crisp 200-dpi light-paper publication PNG to the clipboard."""
        import io

        fig = self.canvas.figure
        buf = io.BytesIO()
        with light_figure(fig):
            fig.savefig(
                buf, format="png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor()
            )
        img = Qg.QImage.fromData(buf.getvalue(), "PNG")
        if not img.isNull():
            Qw.QApplication.clipboard().setImage(img)
        else:
            fig.canvas.draw()
            w, h = fig.canvas.get_width_height()
            Qw.QApplication.clipboard().setImage(
                Qg.QImage(
                    bytes(fig.canvas.buffer_rgba()), w, h, Qg.QImage.Format.Format_RGBA8888
                ).copy()
            )

    def save_figure(self, *args: Any) -> Any:
        import matplotlib as mpl

        with (
            light_figure(self.canvas.figure),
            mpl.rc_context(
                {"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300}
            ),
        ):
            return super().save_figure(*args)
