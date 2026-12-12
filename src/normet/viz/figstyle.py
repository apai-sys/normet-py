"""Print-size layout, journal presets, preflight checks, and print export for figures."""

from __future__ import annotations

import functools
import itertools
import os
import re
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from .style import formula, plain

MM = 25.4
POINTS_PER_MM = 72 / MM
SCRIPT_SHRINK = 0.7
PANEL_LABEL = "normet-panel-label"
TRIM_MM, PAD_MM, MIN_PANEL = 5.0, 2.0, 12.0


@dataclass(frozen=True)
class Preset:
    """Publisher figure specification (sizes in mm and pt; ``None`` when unspecified)."""

    name: str
    source: str
    widths: dict[str, float]
    min_width: float | None = None
    max_width: float | None = None
    max_height: float | None = None
    text: float = 8.0
    ticks: float = 7.0
    title: float = 8.0
    min_text: float | None = None
    max_text: float | None = None
    min_script: float | None = None
    label: str = "a"
    label_bold: bool = True
    label_size: float = 8.0
    max_panels: int | None = None
    dpi: int = 300
    formats: tuple[str, ...] = ("pdf", "eps", "svg", "tiff", "png")
    fonts: tuple[str, ...] = ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")
    notes: tuple[str, ...] = field(default_factory=tuple)


PRESETS: dict[str, Preset] = {
    "elsevier": Preset(
        name="Elsevier",
        source="https://www.elsevier.com/about/policies-and-standards/author/artwork-and-media-instructions/artwork-sizing",
        widths={"single column": 90.0, "1.5 columns": 140.0, "double column": 190.0},
        min_width=30.0,
        max_width=190.0,
        text=7.0,
        ticks=7.0,
        title=7.0,
        min_text=7.0,
        min_script=6.0,
        label="(a)",
        label_bold=False,
        label_size=7.0,
        notes=(
            "About 7 pt for normal text, 6 pt or larger for a sub- or superscript: the guide calls it a rule of thumb.",
            "The guide sets no panel labels: (a) is normet's choice.",
        ),
    ),
    "nature": Preset(
        name="Nature",
        source="https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/",
        widths={"single column": 89.0, "double column": 183.0},
        max_width=183.0,
        max_height=170.0,
        text=7.0,
        ticks=6.0,
        title=7.0,
        min_text=5.0,
        max_text=7.0,
        min_script=5.0,
        label="a",
        label_bold=True,
        label_size=8.0,
        formats=("pdf", "eps", "svg"),
        notes=("Vector files with editable layers; no JPEG, TIFF or PNG for a main figure.",),
    ),
    "copernicus": Preset(
        name="Copernicus (ACP, AMT, ...)",
        source="https://www.atmospheric-chemistry-and-physics.net/submission.html",
        widths={"least width": 80.0},
        min_width=80.0,
        label="(a)",
        label_bold=False,
        label_size=8.0,
        formats=("pdf", "eps", "png", "tiff"),
        notes=(
            "Panel labels are required, lower case in brackets: (a), (b).",
            "One font family, sans-serif.",
            "The page sets no text sizes: normet's own, 8 pt and 7 pt for ticks, stand.",
        ),
    ),
    "acs": Preset(
        name="ACS (ES&T)",
        source="https://researcher-resources.acs.org/publish/author_guidelines?coden=esthag",
        widths={"single column": 240 / POINTS_PER_MM, "double column": 504 / POINTS_PER_MM},
        max_width=504 / POINTS_PER_MM,
        max_height=660 / POINTS_PER_MM,
        text=8.0,
        ticks=8.0,
        title=8.0,
        min_text=8.0,
        min_script=4.5,
        label="(a)",
        label_bold=False,
        label_size=8.0,
        max_panels=4,
        formats=("tiff", "pdf", "eps", "png"),
        notes=(
            "A double-column figure is 300 to 504 pt wide (105.8 to 177.8 mm).",
            "The 660 pt depth includes the caption, 12 pt a line.",
            "Fonts no smaller than 8 pt (submission checklist); 4.5 pt in print.",
            "1200 dpi for black-and-white line art, 600 for greyscale, 300 for colour.",
            "The guide sets no panel labels: (a) is normet's choice.",
        ),
    ),
}


def has_script(text: str) -> bool:
    """Return True if ``text`` contains a mathtext subscript or superscript."""
    return bool(re.search(r"\$[^$]*[_^][^$]*\$", text or ""))


def panel_axes(fig: Any) -> list[Any]:
    """Return visible data panels (excluding colour bars, twins, and off-axes) in reading order."""
    seen: list[tuple[float, ...]] = []
    panels: list[Any] = []
    for ax in fig.axes:
        if (
            not ax.get_visible()
            or not ax.axison
            or ax.get_label() == "<colorbar>"
            or getattr(ax, "_colorbar", None) is not None
        ):
            continue
        box = tuple(round(v, 3) for v in ax.get_position().bounds)
        if box not in seen:
            seen.append(box)
            panels.append(ax)
    return sorted(
        panels, key=lambda a: (-round(a.get_position().y0, 2), round(a.get_position().x0, 2))
    )


def panel_letters(n: int, style: str = "a", start: str = "a") -> list[str]:
    """Generate ``n`` panel labels (``a``, ``(a)``, ``A``, ``(A)``) starting at ``start``."""
    first = ord(start.lower()) - ord("a")
    letters = [chr(ord("a") + first + i) for i in range(n)]
    if style.strip("()").isupper():
        letters = [s.upper() for s in letters]
    return [f"({s})" if style.startswith("(") else s for s in letters]


@contextmanager
def _quiet_layout() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Tight layout not applied")
        warnings.filterwarnings("ignore", message="constrained_layout not applied")
        yield


def _renderer(fig: Any) -> Any:
    with _quiet_layout():
        fig.draw_without_rendering()
    return fig.canvas.get_renderer() if hasattr(fig.canvas, "get_renderer") else fig._get_renderer()


def label_panels(
    fig: Any,
    style: str = "a",
    *,
    bold: bool = True,
    size: float = 8.0,
    start: str = "a",
    face: str | None = None,
) -> list[Any]:
    """Add column-aligned panel letters at the top left of each panel."""
    from matplotlib.transforms import ScaledTranslation

    panels, renderer = panel_axes(fig), _renderer(fig)
    reach: dict[float, float] = {}
    for ax in panels:
        col = round(ax.get_position().x0, 2)
        reach[col] = max(
            reach.get(col, 0.0), ax.get_window_extent(renderer).x0 - ax.get_tightbbox(renderer).x0
        )
    out = []
    for ax, letter in zip(panels, panel_letters(len(panels), style, start), strict=True):
        ax_x0 = ax.get_window_extent(renderer).x0
        max_left = max(0.0, ax_x0 - 2.0 * fig.dpi / 72.0)
        dx = min(reach[round(ax.get_position().x0, 2)], max_left)
        shift = ScaledTranslation(-dx / fig.dpi, 2 / 72, fig.dpi_scale_trans)
        t = ax.text(
            0,
            1,
            letter,
            transform=ax.transAxes + shift,
            ha="left",
            va="bottom",
            fontsize=size,
            fontweight="bold" if bold else "normal",
            clip_on=False,
        )
        if face:
            t.set_fontfamily([face, "sans-serif"])
        t.set_gid(PANEL_LABEL)
        out.append(t)
    return out


def panel_grid(fig: Any) -> tuple[int, int]:
    """Return ``(rows, columns)`` of panels on ``fig``."""
    panels = panel_axes(fig)
    return (
        len({round(a.get_position().y0, 2) for a in panels}),
        len({round(a.get_position().x0, 2) for a in panels}),
    )


def suggest_width(fig: Any, preset: Preset) -> float:
    """Suggest print width in mm from panel column count and ``preset``."""
    widths, cols = sorted(preset.widths.values()), panel_grid(fig)[1]
    if cols <= 1:
        return widths[0]
    if len(widths) > 1:
        return widths[-1]
    wide = widths[0] * cols
    return min(wide, preset.max_width) if preset.max_width else wide


def available_face(names: Sequence[str]) -> str | None:
    """Return the first installed font family in ``names``, or ``None``."""
    from matplotlib import font_manager as fm

    for name in names:
        try:
            fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
            return name
        except ValueError:
            continue
    return None


def _points(size: Any) -> float:
    from matplotlib.font_manager import FontProperties

    return float(FontProperties(size=size).get_size_in_points())


def _bounded(size: float, preset: Preset, script: bool = False) -> float:
    if preset.min_text is not None:
        size = max(size, preset.min_text)
    if script and preset.min_script is not None:
        size = max(size, preset.min_script / SCRIPT_SHRINK)
    return min(size, preset.max_text) if preset.max_text is not None else size


def _wrapped(formatter: Any, change: Callable[[str], str]) -> Any:
    from matplotlib.ticker import Formatter

    class Changed(Formatter):  # type: ignore[misc]
        def __call__(self, x: Any, pos: Any = None) -> str:
            return change(formatter(x, pos))

        def format_ticks(self, values: Any) -> list[str]:
            return [change(s) for s in formatter.format_ticks(values)]

        def get_offset(self) -> str:
            return str(formatter.get_offset())

        def set_locs(self, locs: Any) -> None:
            formatter.set_locs(locs)

        def format_data_short(self, value: Any) -> str:
            return str(formatter.format_data_short(value))

    return Changed()


def _ticks_back(axis: Any, formatter: Any, kw: tuple[dict[str, Any], dict[str, Any]]) -> None:
    axis.set_major_formatter(formatter)
    for now, was in zip((axis._major_tick_kw, axis._minor_tick_kw), kw, strict=True):
        now.clear()
        now.update(was)
    axis.reset_ticks()


def set_legend_columns(leg: Any, ncols: int) -> None:
    """Repack legend entries into ``ncols`` columns."""
    import numpy as np
    from matplotlib.offsetbox import VPacker

    box: Any = getattr(leg, "_legend_handle_box", None)
    columns = list(box.get_children()) if box is not None else []
    leg._ncols = ncols = max(1, int(ncols))
    if not columns:
        return
    items, first = [item for col in columns for item in col.get_children()], columns[0]
    box._children = [
        VPacker(pad=0, sep=first.sep, align=first.align, children=list(part))
        for part in np.array_split(np.array(items, dtype=object), min(ncols, len(items)))
        if len(part)
    ]
    leg.stale = True


def _restore_text(t: Any, size: float, family: list[str], text: str) -> None:
    t.set_fontsize(size)
    t.set_fontfamily(family)
    t.set_text(text)


def _legend_fits(fig: Any, preset: Preset, undo: list[Callable[[], Any]]) -> None:
    from matplotlib.legend import Legend

    renderer, room = _renderer(fig), fig.bbox.width
    for leg in fig.findobj(Legend):
        ncols = ncols0 = getattr(leg, "_ncols", 1)
        while ncols > 1 and leg.get_window_extent(renderer).width > room * 0.98:
            ncols -= 1
            set_legend_columns(leg, ncols)
            renderer = _renderer(fig)
        if ncols != ncols0:
            undo.append(functools.partial(set_legend_columns, leg, ncols0))


def _is_data_line(line: Any) -> bool:
    try:
        many = len(line.get_xdata()) > 2
    except Exception:  # noqa: BLE001
        many = False
    return many or str(line.get_marker()).lower() not in ("none", "", " ")


def restyle(
    fig: Any,
    *,
    legend_loc: str | None = None,
    legend_columns: int | None = None,
    legend_size: float | None = None,
    legend_frame: bool | None = None,
    line_width: float | None = None,
    marker_size: float | None = None,
    tick_size: float | None = None,
    tick_rotation: float | None = None,
) -> None:
    """Apply legend, tick, and data-line styling overrides to a laid-out figure."""
    from matplotlib.legend import Legend
    from matplotlib.lines import Line2D

    legends = list(dict.fromkeys(fig.findobj(Legend)))
    for leg in legends:
        if legend_loc is not None:
            leg.set_loc(legend_loc)
            leg.set_bbox_to_anchor(None)
        if legend_size is not None:
            for t in [*leg.get_texts(), leg.get_title()]:
                t.set_fontsize(legend_size)
        if legend_columns is not None:
            set_legend_columns(leg, legend_columns)
        if legend_frame is not None:
            leg.set_frame_on(legend_frame)
        leg.stale = True
    if tick_size is not None or tick_rotation is not None:
        kw = {
            k: v
            for k, v in (("labelsize", tick_size), ("labelrotation", tick_rotation))
            if v is not None
        }
        for ax in fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_tick_params(**kw)
            ax.stale = True
    if line_width is None and marker_size is None:
        return
    lines = list(dict.fromkeys(line for ax in fig.axes for line in ax.get_lines()))
    data_ids = {id(line) for line in ([ln for ln in lines if _is_data_line(ln)] or lines)}
    seen, targets = {id(line) for line in lines}, [line for line in lines if id(line) in data_ids]
    for leg in legends:
        for line in getattr(leg, "legend_handles", ()) or ():
            if isinstance(line, Line2D) and id(line) not in seen:
                seen.add(id(line))
                targets.append(line)
    for line in targets:
        if line_width is not None:
            line.set_linewidth(line_width)
        if marker_size is not None:
            if str(line.get_marker()).lower() in ("none", "", " "):
                line.set_marker("o" if marker_size > 0 else "None")
            line.set_markersize(marker_size)
        line.stale = True


def _iter_colorbars(fig: Any) -> Iterator[tuple[Any, Any, Any]]:
    for cax in list(fig.axes):
        cb = getattr(cax, "_colorbar", None)
        parent = cb.mappable.axes if cb is not None else None
        if cb is not None and parent is not None and parent is not cax:
            yield cax, cb, parent


def _colorbar_side(cax: Any) -> str | None:
    cb = getattr(cax, "_colorbar", None)
    parent = cb.mappable.axes if cb is not None else None
    if parent is None or parent is cax:
        return None
    c, p = cax.get_position(), parent.get_position()
    return next(
        (
            s
            for s, cond in (
                ("right", c.x0 >= p.x1 - 1e-9),
                ("left", c.x1 <= p.x0 + 1e-9),
                ("top", c.y0 >= p.y1 - 1e-9),
                ("bottom", c.y1 <= p.y0 + 1e-9),
            )
            if cond
        ),
        None,
    )


def _colorbar_opts(cax: Any, parent: Any, side: str | None) -> dict[str, float]:
    info = dict(getattr(cax, "_colorbar_info", None) or {})
    if told := {k: float(info[k]) for k in ("fraction", "pad", "shrink", "aspect") if k in info}:
        return told
    c, p = cax.get_position(), parent.get_position()
    if side in ("right", "left") and p.width:
        vals = (
            c.width / p.width,
            ((c.x0 - p.x1) if side == "right" else (p.x0 - c.x1)) / p.width,
            c.height / p.height if p.height else None,
        )
    elif side in ("top", "bottom") and p.height:
        vals = (
            c.height / p.height,
            ((c.y0 - p.y1) if side == "top" else (p.y0 - c.y1)) / p.height,
            c.width / p.width if p.width else None,
        )
    else:
        return {}
    return {
        k: v
        for k, v in zip(("fraction", "pad", "shrink"), vals, strict=True)
        if v is not None and v > 0
    }


def colorbar_side(fig: Any, side: str | None) -> int:
    """Move colour bars on ``fig`` to ``side`` (``right``/``left``/``top``/``bottom``)."""
    if side is None:
        return 0
    moved = 0
    with _quiet_layout():
        fig.draw_without_rendering()
        for cax, cb, parent in _iter_colorbars(fig):
            if (was := _colorbar_side(cax)) == side:
                continue
            mappable, label, outline, opts = (
                cb.mappable,
                cb.ax.get_ylabel() or cb.ax.get_xlabel(),
                cb.outline.get_linewidth(),
                _colorbar_opts(cax, parent, was),
            )
            cb.remove()
            made = fig.colorbar(mappable, ax=parent, location=side, **opts)
            if label:
                made.set_label(label)
            made.outline.set_linewidth(outline)
            moved += 1
    return moved


def colorbar_size(fig: Any, width_mm: float | None, height_mm: float | None) -> int:
    """Pin each colour bar on ``fig`` to ``width_mm`` × ``height_mm``."""
    if not width_mm or not height_mm:
        return 0
    from matplotlib.transforms import Bbox

    pinned_n = 0
    with _quiet_layout():
        fig.draw_without_rendering()
        fw, fh = fig.get_size_inches() * MM
        w, h = min(width_mm / fw, 1.0), min(height_mm / fh, 1.0)
        for cax, _, _ in _iter_colorbars(fig):
            pos, side = cax.get_position(), _colorbar_side(cax)
            x0 = {"right": pos.x0, "left": pos.x1 - w}.get(side or "", (pos.x0 + pos.x1 - w) / 2)
            y0 = {"top": pos.y0, "bottom": pos.y1 - h}.get(side or "", (pos.y0 + pos.y1 - h) / 2)
            box = Bbox.from_bounds(min(max(x0, 0.0), 1.0 - w), min(max(y0, 0.0), 1.0 - h), w, h)

            def pinned(ax: Any, renderer: Any, box: Bbox = box) -> Bbox:
                ax._box_aspect = None
                return box

            cax.set_axes_locator(pinned)
            cax.stale = True
            pinned_n += 1
    return pinned_n


def to_print(
    fig: Any,
    preset: Preset,
    width: float | None = None,
    height: float | None = None,
    *,
    labels: str | None = None,
    label_bold: bool | None = None,
    start: str = "a",
    formulas: bool = True,
    title: bool = False,
    text_scale: float = 1.0,
) -> Callable[[], None]:
    """Lay ``fig`` out at print size in ``preset``'s typography and return an undo callback."""
    import matplotlib as mpl
    from matplotlib.layout_engine import PlaceHolderLayoutEngine
    from matplotlib.text import Text

    undo: list[Callable[[], Any]] = []
    w0, h0 = fig.get_size_inches()
    engine0 = fig.get_layout_engine()
    w = (width or suggest_width(fig, preset)) / MM
    h = (
        height / MM
        if height
        else min(w * h0 / w0, preset.max_height / MM)
        if preset.max_height
        else w * h0 / w0
    )
    face, base = available_face(preset.fonts), _points(mpl.rcParams["axes.labelsize"])

    for t in [
        getattr(fig, "_suptitle", None),
        *(
            t
            for ax in fig.axes
            for t in (ax.title, getattr(ax, "_left_title", None), getattr(ax, "_right_title", None))
        ),
    ]:
        if t is not None and t.get_text().strip() and t.get_visible() != title:
            t.set_visible(title)
            undo.append(functools.partial(t.set_visible, not title))

    def faced(families: list[str]) -> list[str]:
        return ([face] + [f for f in families if f != face]) if face else families

    from matplotlib.ticker import ScalarFormatter

    role: dict[int, float] = {}
    sci_offsets: set[int] = set()
    for ax in fig.axes:
        for t in (ax.title, getattr(ax, "_left_title", None), getattr(ax, "_right_title", None)):
            if t is not None:
                role[id(t)] = preset.title
        role[id(ax.xaxis.label)] = role[id(ax.yaxis.label)] = preset.text
        role[id(ax.xaxis.offsetText)] = role[id(ax.yaxis.offsetText)] = preset.ticks
        for axis in (ax.xaxis, ax.yaxis):
            fmt_obj = axis.get_major_formatter()
            if isinstance(fmt_obj, ScalarFormatter) and getattr(fmt_obj, "_useMathText", False):
                sci_offsets.add(id(axis.offsetText))
    for leg in [ax.get_legend() for ax in fig.axes] + list(fig.legends):
        if leg is not None:
            for t in [*leg.get_texts(), leg.get_title()]:
                role[id(t)] = preset.text
    for name, sz in (
        ("_suptitle", preset.title),
        ("_supxlabel", preset.text),
        ("_supylabel", preset.text),
    ):
        if (t := getattr(fig, name, None)) is not None:
            role[id(t)] = sz
    ticks = {
        tid
        for ax in fig.axes
        for axis in (ax.xaxis, ax.yaxis)
        for tick in axis.get_major_ticks() + axis.get_minor_ticks()
        for tid in (id(tick.label1), id(tick.label2))
    }

    for t in fig.findobj(Text):
        if id(t) in ticks:
            continue
        sz0, fam0, txt0 = t.get_fontsize(), list(t.get_fontfamily()), t.get_text()
        undo.append(functools.partial(_restore_text, t, sz0, fam0, txt0))
        text = formula(txt0) if formulas else txt0
        t.set_text(text)
        t.set_fontsize(
            _bounded(
                role.get(id(t), sz0 * preset.text / base),
                preset,
                has_script(text) or id(t) in sci_offsets,
            )
        )
        t.set_fontfamily(faced(fam0))

    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            shown, major = axis.get_ticklabels(), axis.get_major_formatter()
            family0 = list(shown[0].get_fontfamily()) if shown else ["sans-serif"]
            undo.append(
                functools.partial(
                    _ticks_back, axis, major, (dict(axis._major_tick_kw), dict(axis._minor_tick_kw))
                )
            )
            script = False
            if formulas:
                axis.set_major_formatter(_wrapped(major, formula))
                script = any(has_script(formula(t.get_text())) for t in shown)
            axis.set_tick_params(
                which="both",
                labelsize=_bounded(preset.ticks, preset, script),
                labelfontfamily=faced(family0),
            )

    fig.set_size_inches(w, h, forward=False)
    undo.append(lambda: fig.set_size_inches(w0, h0, forward=False))
    has_polar = any(getattr(a, "name", "") == "polar" for a in fig.axes)
    if isinstance(engine0, type(None) | PlaceHolderLayoutEngine):
        if has_polar:
            fig.set_layout_engine("tight", rect=(0.04, 0.0, 0.99, 1.0))
        else:
            fig.set_layout_engine("tight")
        undo.append(lambda: fig.set_layout_engine(engine0))
    elif has_polar and hasattr(engine0, "get") and hasattr(engine0, "set"):
        params0 = engine0.get()
        if "rect" in params0:
            rect0 = params0["rect"]
            # ConstrainedLayoutEngine uses (left, bottom, width, height); TightLayoutEngine uses (l, b, r, t).
            if type(engine0).__name__ == "ConstrainedLayoutEngine":
                engine0.set(rect=(0.045, 0.0, 0.945, 1.0))
            else:
                engine0.set(rect=(0.04, 0.0, 0.99, 1.0))
            undo.append(functools.partial(engine0.set, rect=rect0))
    _legend_fits(fig, preset, undo)
    if not height:
        cap = preset.max_height / MM if preset.max_height else 4 * w
        for _ in range(6):
            low = min(
                (
                    a.get_window_extent(_renderer(fig)).height / fig.dpi * MM
                    for a in panel_axes(fig)
                ),
                default=MIN_PANEL,
            )
            if low >= MIN_PANEL - 0.5 or h >= cap:
                break
            h = min(cap, h + (MIN_PANEL - low) * panel_grid(fig)[0] / MM)
            fig.set_size_inches(w, h, forward=False)
        drawn = fig.get_tightbbox(_renderer(fig)).height
        for _ in range(3):
            if h - drawn <= TRIM_MM / MM:
                break
            was, h = h, max(drawn + PAD_MM / MM, MIN_PANEL / MM)
            fig.set_size_inches(w, h, forward=False)
            now = fig.get_tightbbox(_renderer(fig)).height
            if now < drawn - 0.5 / MM:
                h = was
                fig.set_size_inches(w, h, forward=False)
                break
            drawn = now
    if labels:
        made = label_panels(
            fig,
            labels,
            bold=preset.label_bold if label_bold is None else label_bold,
            size=preset.label_size,
            start=start,
            face=face,
        )
        undo.append(lambda: [t.remove() for t in made])
    if text_scale and abs(float(text_scale) - 1.0) > 1e-6:
        factor = float(text_scale)
        for t in fig.findobj(Text):
            if t.get_text().strip() and t.get_gid() != PANEL_LABEL:
                sz_was = t.get_fontsize()
                t.set_fontsize(max(3.0, sz_was * factor))
                undo.append(functools.partial(t.set_fontsize, sz_was))
        for ax in fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                shown = axis.get_ticklabels()
                if shown:
                    sz_was = shown[0].get_fontsize()
                    axis.set_tick_params(which="both", labelsize=max(3.0, sz_was * factor))

    def put_back() -> None:
        for step in reversed(undo):
            step()

    return put_back


@dataclass(frozen=True)
class Finding:
    """One publisher-guide requirement evaluated on a drawn figure."""

    ok: bool
    about: str
    said: str


def drawn_texts(fig: Any) -> list[Any]:
    """Return non-empty visible ``Text`` artists actually drawn on ``fig``."""
    from matplotlib.text import Text

    drawn, draw = [], Text.draw

    def record(self: Any, renderer: Any) -> Any:
        if self.get_visible() and self.get_text().strip():
            drawn.append(self)
        return draw(self, renderer)

    Text.draw = record  # type: ignore[method-assign]
    try:
        with _quiet_layout():
            fig.draw_without_rendering()
    finally:
        Text.draw = draw  # type: ignore[method-assign]
    return drawn


def _tick_clashes(fig: Any, drawn: list[Any]) -> list[str]:
    renderer, shown, panels = _renderer(fig), {id(t) for t in drawn}, panel_axes(fig)
    out = []
    for ax, name in zip(panels, panel_letters(len(panels)), strict=True):
        for axis, which in ((ax.xaxis, "x"), (ax.yaxis, "y")):
            boxes = sorted(
                (
                    t.get_window_extent(renderer)
                    for t in axis.get_ticklabels(which="both")
                    if id(t) in shown
                ),
                key=(lambda b: b.x0) if which == "x" else (lambda b: b.y0),
            )
            if any(a.overlaps(b.shrunk(0.98, 0.98)) for a, b in itertools.pairwise(boxes)):
                out.append(f"the {which} axis of panel {name}")
    return out


def _face(t: Any) -> str:
    from matplotlib import font_manager as fm

    return str(fm.get_font(fm.findfont(t.get_fontproperties())).family_name)


def preflight(fig: Any, preset: Preset) -> list[Finding]:
    """Evaluate ``fig`` as drawn against ``preset``'s publisher requirements."""
    out: list[Finding] = []
    w, h = (float(v) * MM for v in fig.get_size_inches())
    widths = ", ".join(f"{k} {v:.0f} mm" for k, v in preset.widths.items())
    if preset.max_width is not None and w > preset.max_width + 0.5:
        out.append(
            Finding(
                False,
                "width",
                f"{w:.0f} mm wide: wider than {preset.name}'s {preset.max_width:.0f} mm ({widths}).",
            )
        )
    elif preset.min_width is not None and w < preset.min_width - 0.5:
        out.append(
            Finding(
                False,
                "width",
                f"{w:.0f} mm wide: narrower than {preset.name}'s least, {preset.min_width:.0f} mm.",
            )
        )
    else:
        out.append(Finding(True, "width", f"{w:.0f} mm wide ({widths})."))
    out.append(
        Finding(
            preset.max_height is None or h <= preset.max_height + 0.5,
            "height",
            f"{h:.0f} mm high; at most {preset.max_height:.0f} mm."
            if preset.max_height is not None
            else f"{h:.0f} mm high.",
        )
    )

    drawn = drawn_texts(fig)
    if own := [t for t in drawn if t.get_gid() != PANEL_LABEL]:
        small = min(own, key=lambda t: t.get_fontsize())
        size, least = small.get_fontsize(), preset.min_text
        out.append(
            Finding(
                least is None or size >= least - 0.05,
                "text",
                f"Smallest text {size:.1f} pt ({plain(small.get_text())[:30]!r})"
                + (f"; at least {least:g} pt." if least is not None else "."),
            )
        )
        if scripts := [t for t in own if has_script(t.get_text())]:
            s = min(scripts, key=lambda t: t.get_fontsize())
            size, least = (
                s.get_fontsize() * SCRIPT_SHRINK,
                (preset.min_script if preset.min_script is not None else preset.min_text),
            )
            out.append(
                Finding(
                    least is None or size >= least - 0.05,
                    "script",
                    f"Smallest sub- or superscript {size:.1f} pt ({plain(s.get_text())[:30]!r})"
                    + (f"; at least {least:g} pt." if least is not None else "."),
                )
            )
        if preset.max_text is not None:
            big = max(own, key=lambda t: t.get_fontsize())
            out.append(
                Finding(
                    big.get_fontsize() <= preset.max_text + 0.05,
                    "largest text",
                    f"Largest text {big.get_fontsize():.1f} pt ({plain(big.get_text())[:30]!r}); at most {preset.max_text:g} pt, the panel labels aside.",
                )
            )
        faces, wanted = (
            sorted({_face(t) for t in drawn}),
            [f for f in preset.fonts if f in ("Arial", "Helvetica")],
        )
        has_face = any(f in faces for f in wanted)
        out.append(
            Finding(
                has_face or not wanted,
                "face",
                "Drawn in "
                + ", ".join(faces)
                + "."
                + ("" if has_face else f" {preset.name} asks for {' or '.join(wanted)}."),
            )
        )
    clashes = _tick_clashes(fig, drawn)
    out.append(
        Finding(
            not clashes,
            "tick labels",
            "Tick labels overlap on " + "; ".join(clashes) + ": a wider figure, or fewer ticks."
            if clashes
            else "No tick labels overlap.",
        )
    )
    if preset.max_panels is not None:
        n = len(panel_axes(fig))
        out.append(
            Finding(
                n <= preset.max_panels,
                "panels",
                f"{n} panel(s); {preset.name} asks for {preset.max_panels} or fewer.",
            )
        )
    return out


def save_for_print(
    fig: Any,
    path: Any,
    preset: Preset | None = None,
    *,
    fmt: str | None = None,
    dpi: int | None = None,
) -> Any:
    """Save ``fig`` at exact figure dimensions with Type-42/editable fonts."""
    import matplotlib as mpl

    fmt = (fmt or os.path.splitext(str(path))[1].lstrip(".") or "pdf").lower()
    kw: dict[str, Any] = (
        {"pil_kwargs": {"compression": "tiff_lzw"}} if fmt in ("tif", "tiff") else {}
    )
    if fmt == "svg":
        kw.update({"transparent": True, "facecolor": "none", "edgecolor": "none"})
    else:
        kw["facecolor"] = fig.get_facecolor()
    with (
        mpl.rc_context(
            {
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "svg.fonttype": "none",
                "savefig.bbox": "standard",
            }
        ),
        _quiet_layout(),
    ):
        fig.savefig(
            path, format=fmt, dpi=dpi or (preset.dpi if preset else 300), pad_inches=0, **kw
        )
    return path
