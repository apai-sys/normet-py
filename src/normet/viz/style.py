"""Shared journal figure style, chemical formula formatter, and series helpers."""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterable
from typing import Any, TypeVar

PALETTE: list[str] = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#E69F00",
    "#56B4E9",
    "#CC79A7",
    "#F0E442",
    "#332288",
    "#882255",
    "#44AA99",
    "#999933",
    "#AA4499",
]
# Nature / ACP / ES&T colorblind-safe Okabe-Ito publication semantic slots (1:1 parity with cume)
OBSERVED, MODELLED, COMPONENT = "#0072B2", "#D55E00", "#0072B2"
SECONDARY, TERTIARY, NEUTRAL = "#009E73", "#E69F00", "#7F8793"
INK, REFERENCE = "#1A1A1A", "#8A929C"

LIGHT = {
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "axes.edgecolor": "#262626",
    "grid.color": "#E5E5EA",
    "figure.edgecolor": "#FFFFFF",
}
RC: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "Liberation Sans", "sans-serif"],
    "mathtext.fontset": "dejavusans",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.prop_cycle": None,
    "axes.linewidth": 0.6,
    "axes.titlesize": 8.5,
    "axes.titlelocation": "left",
    "axes.titlepad": 4.0,
    "axes.labelsize": 8.0,
    "axes.labelpad": 3.0,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.grid": False,
    "axes.axisbelow": True,
    "axes.formatter.useoffset": False,
    "axes.formatter.limits": (-4, 5),
    "lines.linewidth": 1.0,
    "lines.markersize": 4.0,
    "patch.linewidth": 0.6,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "xtick.major.pad": 2.5,
    "ytick.major.pad": 2.5,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.8,
    "legend.fontsize": 7.0,
    "legend.title_fontsize": 7.0,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.2,
    "legend.borderaxespad": 0.3,
    "figure.titlesize": 9.0,
    "figure.labelsize": 8.0,
    "figure.titleweight": "normal",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    **LIGHT,
}
TEXT_SIZE, SMALL_SIZE, GAP_SPACINGS = RC["axes.labelsize"], 6.0, 5.0
_CJK_FALLBACKS = [
    "sans-serif",
    "PingFang SC",
    "Hiragino Sans GB",
    "STHeiti",
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "WenQuanYi Zen Hei",
    "Arial Unicode MS",
]
F = TypeVar("F", bound=Callable[..., Any])


def _installed_families(families: list[str]) -> list[str]:
    try:
        from matplotlib import font_manager

        have = {f.name for f in font_manager.fontManager.ttflist}
    except Exception:  # noqa: BLE001
        return families
    return [f for f in families if f in ("sans-serif", "serif", "monospace") or f in have]


def rc() -> Any:
    """Return the style's rcParams dict with installed CJK fallbacks and Okabe-Ito cycle."""
    from cycler import cycler

    out = dict(RC)
    out["font.family"] = _installed_families(_CJK_FALLBACKS)
    out["axes.prop_cycle"] = cycler(color=PALETTE)
    return out


def apply_style() -> None:
    """Apply normet's journal style to the matplotlib session."""
    import matplotlib as mpl

    mpl.rcParams.update(rc())


def _hold_ticks(fig: Any) -> None:
    for ax in getattr(fig, "axes", []):
        for axis in ("x", "y"):
            for which in ("major", "minor"):
                ax.tick_params(
                    axis=axis,
                    which=which,
                    direction=RC[f"{axis}tick.direction"],
                    length=RC[f"{axis}tick.{which}.size"],
                    width=RC[f"{axis}tick.{which}.width"],
                    labelsize=RC[f"{axis}tick.labelsize"],
                    color=RC[f"{axis}tick.color"],
                    labelcolor=RC[f"{axis}tick.color"],
                )


def styled(fn: F) -> F:
    """Decorator that draws a plotting function inside normet's journal style."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        import matplotlib as mpl

        with mpl.rc_context(rc()):
            out = fn(*args, **kwargs)
            fig = out if hasattr(out, "add_subplot") else getattr(out, "figure", None)
            if fig is not None:
                _hold_ticks(fig)
        return out

    return wrapper  # type: ignore[return-value]


_TABLE = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As "
    "Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd "
    "Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu"
)
_ELEMENTS = frozenset(_TABLE.split())
_NOT_A_FORMULA = re.compile(r"(?:OC|EC|OP)\d?|S2")
_PM = re.compile(r"(?<![\w.$\\])PM(\d+(?:\.\d+)?)(?![\w$])")
_FORMULA = re.compile(r"(?<![\w.$\\])((?:[A-Z][a-z]?\d*)+)(\^?\d*[+\-−])?(?![\w$])")
_PART = re.compile(r"([A-Z][a-z]?)(\d*)")
_SUB = str.maketrans("0123456789+-−=()", "₀₁₂₃₄₅₆₇₈₉₊₋₋₌₍₎")
_SUP = str.maketrans("0123456789+-−=()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾")
_SCRIPT = re.compile(r"([_^])(?:\{([^{}]*)\}|(\S))")
_CJK = re.compile(r"[\u4e00-\u9fff]")


def _formula(match: re.Match[str]) -> str:
    body, charge = match.group(1), match.group(2) or ""
    if _NOT_A_FORMULA.fullmatch(body):
        return match.group(0)
    parts = _PART.findall(body)
    if not parts or any(sym not in _ELEMENTS for sym, _ in parts):
        return match.group(0)
    charge = charge.lstrip("^").replace("−", "-")
    if charge and not charge[:-1]:
        sym, count = parts[-1]
        if len(parts) == 1 and count:
            parts, charge = [(sym, "")], count + charge
        elif len(count) > 1:
            parts[-1], charge = (sym, count[:-1]), count[-1] + charge
    if not charge and not any(count and count != "1" for _, count in parts):
        return match.group(0)
    out = "".join(sym + (f"_{{{count}}}" if count else "") for sym, count in parts)
    sup = f"^{{{charge}}}" if charge else ""
    return f"$\\mathregular{{{out}{sup}}}$"


def formula(text: Any) -> str:
    """Format chemical formulas (NO2, PM2.5, SO42-, ...) as matplotlib mathtext.

    When *text* also contains CJK characters, returns Unicode sub/superscripts instead of
    mathtext so Matplotlib does not render Chinese glyphs through mathtext's Latin-only
    font (matching cume's `_formula_in_text`).
    """
    text = "" if text is None else str(text)
    if not text or "$" in text:
        return text
    out = _FORMULA.sub(_formula, _PM.sub(lambda m: f"$\\mathregular{{PM_{{{m.group(1)}}}}}$", text))
    return plain(out) if _CJK.search(out) else out


def _plain_math(body: str) -> str:
    body = re.sub(r"\\mathregular\{(.*)\}", r"\1", body)
    body = _SCRIPT.sub(
        lambda m: (m.group(2) if m.group(2) is not None else m.group(3)).translate(
            _SUB if m.group(1) == "_" else _SUP
        ),
        body,
    )
    return body.replace("{", "").replace("}", "")


def plain(text: str) -> str:
    """Convert mathtext sub/superscripts in ``text`` to Unicode characters."""
    return re.sub(r"\$([^$]*)\$", lambda m: _plain_math(m.group(1)), text or "")


def format_time_axis(ax: Any, label: str | None = None) -> None:
    """Apply concise date ticks and optional x-axis label to ``ax``."""
    import matplotlib.dates as mdates

    locator = mdates.AutoDateLocator(minticks=3, maxticks=9)  # type: ignore[no-untyped-call]
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))  # type: ignore[no-untyped-call]
    if label is not None:
        ax.set_xlabel(label)


def outer_ticks(axes: Iterable[Any]) -> None:
    """Hide x-tick labels and offset text on all but the bottom visible panel."""
    visible = [ax for ax in axes if ax.get_visible()]
    for ax in visible[:-1]:
        ax.tick_params(labelbottom=False)
        ax.set_xlabel("")
        ax.xaxis.offsetText.set_visible(False)


def zero_line(ax: Any) -> None:
    """Draw a thin reference line at y = 0 behind the data."""
    ax.axhline(0.0, color=REFERENCE, lw=0.6, zorder=0.9)


def cutoff_line(ax: Any, at: Any) -> None:
    """Draw a dotted vertical intervention cutoff line."""
    ax.axvline(at, color=INK, ls=(0, (2, 2)), lw=0.7, zorder=1.5)


def grid(ax: Any, axis: str = "both") -> None:
    """Draw a faint grid underneath plotted data."""
    ax.grid(True, axis=axis, color=LIGHT["grid.color"], lw=0.5)
    ax.set_axisbelow(True)


def legend(ax: Any, **kwargs: Any) -> Any:
    """Draw a frameless legend if ``ax`` has labelled artists."""
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return None
    kwargs.setdefault("loc", "best")
    return ax.legend(handles, labels, **kwargs)


def colorbar(fig: Any, mappable: Any, ax: Any, label: str | None = None, **kwargs: Any) -> Any:
    """Attach a slim journal-styled colour bar to ``ax``."""
    kwargs.setdefault("fraction", 0.04)
    kwargs.setdefault("pad", 0.03)
    kwargs.setdefault("aspect", 30)
    cbar = fig.colorbar(mappable, ax=ax, **kwargs)
    cbar.outline.set_linewidth(RC["axes.linewidth"])
    cbar.ax.tick_params(width=RC["xtick.major.width"], length=RC["xtick.major.size"])
    if label:
        cbar.set_label(label)
    return cbar


def break_at_gaps(x: Any, *ys: Any) -> tuple[Any, tuple[Any, ...]]:
    """Insert NaN rows into gaps exceeding ``GAP_SPACINGS`` times the median step."""
    import numpy as np
    import pandas as pd

    if len(x) < 3:
        return x, ys
    tz = None
    try:
        if isinstance(x, pd.DatetimeIndex) or np.issubdtype(np.asarray(x).dtype, np.datetime64):
            idx = pd.DatetimeIndex(x)
            tz, t, is_time = (
                idx.tz,
                idx.as_unit("ns").to_numpy(dtype="datetime64[ns]").view(np.int64),
                True,
            )
        else:
            t, is_time = np.asarray(x).astype(float), False
    except (TypeError, ValueError):
        return x, ys
    step = np.diff(t)
    if np.any(step < 0) or not np.any(step > 0):
        return x, ys
    gaps = np.flatnonzero(step > GAP_SPACINGS * np.median(step[step > 0]))
    if not len(gaps):
        return x, ys
    t_new = np.insert(t.astype(float), gaps + 1, (t[gaps] + t[gaps + 1]) / 2.0)
    x_new: Any = pd.DatetimeIndex(t_new.astype(np.int64)) if is_time else t_new
    if is_time and tz is not None:
        x_new = x_new.tz_localize("UTC").tz_convert(tz)
    return x_new, tuple(np.insert(np.asarray(y, dtype=float), gaps + 1, np.nan, axis=0) for y in ys)


def series_width(n: int, *, emphasis: bool = False) -> float:
    """Line width scaled to series density ``n``."""
    return (0.5 if n > 1500 else 0.9 if n > 300 else 1.2) + (0.3 if emphasis else 0.0)


def line(ax: Any, x: Any, y: Any, *, emphasis: bool = False, **kwargs: Any) -> Any:
    """Plot a gap-broken time series with density-scaled line width."""
    xs, (ys,) = break_at_gaps(x, y)
    kwargs.setdefault("lw", series_width(len(xs), emphasis=emphasis))
    return ax.plot(xs, ys, **kwargs)


def band(ax: Any, x: Any, lo: Any, hi: Any, **kwargs: Any) -> Any:
    """Shade a gap-broken interval between ``lo`` and ``hi``."""
    xs, (los, his) = break_at_gaps(x, lo, hi)
    kwargs.setdefault("lw", 0)
    kwargs.setdefault("alpha", 0.18)
    return ax.fill_between(xs, los, his, **kwargs)
