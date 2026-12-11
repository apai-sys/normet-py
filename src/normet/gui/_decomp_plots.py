"""Emission and meteorology decomposition figures for the GUI."""

from __future__ import annotations

from typing import Any

import pandas as pd

from normet.viz import style as S

OBS_COLOR, NORM_COLOR, COMP_COLOR, NOISE_COLOR = S.OBSERVED, S.MODELLED, S.COMPONENT, S.NEUTRAL
EMI_COMPONENTS = [
    ("date_unix", "Trend (long-term)"),
    ("day_julian", "Seasonal (annual)"),
    ("weekday", "Weekly cycle"),
    ("hour", "Diurnal cycle"),
    ("emi_noise", "Short-term (noise)"),
]
_META_COLS = {
    "date",
    "observed",
    "predicted",
    "emi_total",
    "emi_base",
    "emi_noise",
    "met_total",
    "met_explained",
    "met_base",
    "met_noise",
    "residual",
}
_EMI_COMP_COLS = {c for c, _ in EMI_COMPONENTS}
_CYCLE_OF = {"hour": "hour", "weekday": "weekday"}


def indexed_result(res: pd.DataFrame) -> pd.DataFrame:
    return res.set_index("date") if "date" in res.columns else res


def met_contribution_columns(res: pd.DataFrame) -> list[str]:
    return [
        c
        for c in res.columns
        if c not in _META_COLS
        and c not in _EMI_COMP_COLS
        and not str(c).endswith(("_se", "_ci_low", "_ci_high", "_factor"))
        and pd.api.types.is_numeric_dtype(res[c])
    ]


def _time_series_axes(axes: list[Any], index: Any) -> None:
    for ax in axes:
        ax.margins(x=0)
        S.grid(ax)
    if isinstance(index, pd.DatetimeIndex):
        S.format_time_axis(axes[-1])
    S.outer_ticks(axes)


def _lw(d: pd.DataFrame) -> float:
    return 0.5 if len(d) > 1500 else 0.9


@S.styled
def emission_figure(
    res: pd.DataFrame, target: str = "", cycles_from: pd.DataFrame | None = None
) -> Any:
    """STL-style emission decomposition figure with optional side diurnal/weekly cycle profiles."""
    import matplotlib.pyplot as plt

    from normet.viz.plotting import profile_axes, usable_cycles

    from .figure_interact import _figure_note

    d = indexed_result(res)
    full = indexed_result(cycles_from) if cycles_from is not None else d
    comps, can = (
        [(c, lbl) for c, lbl in EMI_COMPONENTS if c in d.columns],
        set(usable_cycles(full.index)),
    )
    cyclic = [(c, lbl) for c, lbl in comps if _CYCLE_OF.get(c) in can]
    stacked = [(c, lbl) for c, lbl in comps if (c, lbl) not in cyclic]
    n = 1 + len(stacked)
    fig = plt.figure(figsize=(8.5 if cyclic else 8, 1.15 * n + 0.6), layout="constrained")
    gs = fig.add_gridspec(
        n,
        2 if cyclic else 1,
        height_ratios=[1.6] + [1] * len(stacked),
        width_ratios=[3, 1] if cyclic else None,
    )
    axes = [fig.add_subplot(gs[0, 0])]
    axes.extend(fig.add_subplot(gs[i, 0], sharex=axes[0]) for i in range(1, n))
    lw, name, panels = _lw(d), S.formula(target), []
    ax, top_series = axes[0], []
    if "observed" in d.columns:
        S.line(ax, d.index, d["observed"], lw=lw, color=OBS_COLOR, alpha=0.45, label="observed")
        top_series.append(("observed", d["observed"]))
    S.line(
        ax, d.index, d["emi_total"], lw=lw + 0.2, color=NORM_COLOR, label="normalised (emi_total)"
    )
    top_series.append(("normalised", d["emi_total"]))
    base = float(d["emi_base"].iloc[0]) if "emi_base" in d.columns else float("nan")
    ax.set_title(
        f"Meteorologically normalised {name} — decomposed into time scales (baseline = {base:.1f})"
    )
    ax.set_ylabel(name)
    S.legend(ax, loc="upper right", ncols=2)
    panels.append((ax, d.index, top_series))
    for ax, (col, label) in zip(axes[1:], stacked, strict=False):
        series = d[col]
        if col == "date_unix" and "emi_base" in d.columns:
            series = series + d["emi_base"]
            S.line(ax, d.index, series, lw=1.0, color=COMP_COLOR)
        else:
            S.line(
                ax, d.index, series, lw=lw, color=NOISE_COLOR if col == "emi_noise" else COMP_COLOR
            )
            S.zero_line(ax)
        ax.set_title(f"{label}   σ = {full[col].std():.2f}")
        panels.append((ax, d.index, [(label, series)]))
    _time_series_axes(axes, d.index)
    fig.align_ylabels(axes)
    _figure_note(fig, {"series": panels})
    if cyclic:
        side = gs[:, 1].subgridspec(len(cyclic), 1)
        for i, (col, label) in enumerate(cyclic):
            axc = fig.add_subplot(side[i, 0])
            profile_axes(axc, full[col], _CYCLE_OF[col], color=COMP_COLOR, band="iqr")
            S.zero_line(axc)
            axc.set_title(f"{label}   σ = {full[col].std():.2f}")
    return fig


@S.styled
def meteorology_figure(
    res: pd.DataFrame, target: str = "", top_k: int = 5, cycles_from: pd.DataFrame | None = None
) -> Any:
    """Meteorological influence stack with top-k contributors and σ ranking bar chart."""
    import matplotlib.pyplot as plt

    from .figure_interact import _figure_note

    d = indexed_result(res)
    full = indexed_result(cycles_from) if cycles_from is not None else d
    contribs = met_contribution_columns(d)
    sigma = {c: float(full[c].std()) for c in contribs}
    if "met_noise" in full.columns:
        sigma["met_noise"] = float(full["met_noise"].std())
    top = sorted(contribs, key=lambda c: sigma[c], reverse=True)[:top_k]
    n_left = 1 + len(top)
    fig = plt.figure(figsize=(8.5, 1.15 * n_left + 0.6), layout="constrained")
    gs = fig.add_gridspec(n_left, 2, width_ratios=[3, 1])
    lw, name, ax0 = _lw(d), S.formula(target), fig.add_subplot(gs[0, 0])
    S.line(ax0, d.index, d["met_total"], lw=lw, color=S.INK)
    S.zero_line(ax0)
    ax0.set_title(
        f"Meteorological influence on {name}: observed − normalised   σ = {full['met_total'].std():.2f}"
    )
    left, panels = [ax0], [(ax0, d.index, [("met_total", d["met_total"])])]
    for i, col in enumerate(top, start=1):
        ax = fig.add_subplot(gs[i, 0], sharex=ax0)
        S.line(ax, d.index, d[col], lw=lw, color=COMP_COLOR)
        S.zero_line(ax)
        ax.set_title(f"{col}   σ = {sigma[col]:.2f}")
        left.append(ax)
        panels.append((ax, d.index, [(col, d[col])]))
    _time_series_axes(left, d.index)
    fig.align_ylabels(left)
    axr = fig.add_subplot(gs[:, 1])
    order = sorted(sigma, key=sigma.get)
    axr.barh(
        order,
        [sigma[c] for c in order],
        color=[NOISE_COLOR if c == "met_noise" else COMP_COLOR for c in order],
        height=0.6,
    )
    axr.set_title("Influence ranking")
    axr.set_xlabel(f"σ of contribution ({name})" if name else "σ of contribution")
    S.grid(axr, axis="x")
    axr.tick_params(axis="y", length=0)
    for side in ("top", "right"):
        axr.spines[side].set_visible(False)
    _figure_note(fig, {"series": panels, "bars": [(axr, order, [sigma[c] for c in order], "σ")]})
    return fig
