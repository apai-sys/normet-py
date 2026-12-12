"""Multi-scale scale-space cascade and detail-band energy figure."""

from __future__ import annotations

from typing import Any

import pandas as pd

from normet.viz import style as S

from ._decomp_plots import NOISE_COLOR, _lw, _time_series_axes

SCALE_COLORS = ["#9ECAE1", "#4292C6", "#08519C", S.MODELLED]
_BAND_COLORS = {"D_fast": SCALE_COLORS[0], "D_meso": SCALE_COLORS[1], "D_slow": SCALE_COLORS[2]}
_BAND_DEFS = [
    ("D_fast", "fast_days", "meso_days", "synoptic / sub-monthly residual"),
    ("D_meso", "meso_days", "slow_days", "intra-seasonal residual"),
    ("D_slow", "slow_days", None, "residual non-stationarity"),
]


def available_bands(result: dict) -> list[tuple[str, str]]:
    return [
        (k, f"{k} = Y_{result[hi]} − Y_{'∞' if lo is None else result[lo]}   ({note})")
        for k, hi, lo, note in _BAND_DEFS
        if (s := result.get(k)) is not None and len(s)
    ]


@S.styled
def multiscale_figure(result: dict, target: str = "", sigma_from: dict | None = None) -> Any:
    """Plot scale-space cascade, detail bands, and per-band σ energy bar chart."""
    import matplotlib.pyplot as plt

    full, bands = (sigma_from if sigma_from is not None else result), available_bands(result)
    n = 1 + len(bands)
    fig = plt.figure(figsize=(8.5, 1.15 * n + 0.6), layout="constrained")
    gs = fig.add_gridspec(n, 2, width_ratios=[3, 1], height_ratios=[1.6] + [1] * len(bands))
    ax0, index = fig.add_subplot(gs[0, 0]), None
    scales = [
        ("Y_fast", f"Y_{result['fast_days']}"),
        ("Y_meso", f"Y_{result['meso_days']}"),
        ("Y_slow", f"Y_{result['slow_days']}"),
        ("Y_inf", "Y_∞ (normalised)"),
    ]
    for (key, label), color in zip(scales, SCALE_COLORS, strict=True):
        if (series := result.get(key)) is not None and len(series):
            index = series.index if index is None else index
            S.line(
                ax0,
                series.index,
                series.values,
                lw=0.9 if key == "Y_inf" else 0.7,
                color=color,
                label=label,
                zorder=3 if key == "Y_inf" else 2,
            )
    name = S.formula(target)
    ax0.set_title(f"Scale-space cascade of meteorologically normalised {name}".strip())
    ax0.set_ylabel(name)
    S.legend(ax0, loc="upper right", ncols=4)
    left, sigmas = [ax0], {}
    for i, (key, label) in enumerate(bands, start=1):
        s, sigmas[key] = result[key], float(full[key].std())
        ax = fig.add_subplot(gs[i, 0], sharex=ax0)
        S.line(ax, s.index, s.values, lw=_lw(pd.DataFrame(index=s.index)), color=_BAND_COLORS[key])
        S.zero_line(ax)
        ax.set_title(f"{label}   σ = {sigmas[key]:.2f}")
        left.append(ax)
    _time_series_axes(left, index if index is not None else pd.Index([]))
    fig.align_ylabels(left)
    axr = fig.add_subplot(gs[:, 1])
    if sigmas:
        order = sorted(sigmas, key=sigmas.get)
        axr.barh(
            order, [sigmas[k] for k in order], color=[_BAND_COLORS[k] for k in order], height=0.6
        )
        axr.set_title("Energy by band (σ)")
        S.grid(axr, axis="x")
        axr.tick_params(axis="y", length=0)
        for side in ("top", "right"):
            axr.spines[side].set_visible(False)
    else:
        axr.text(0.5, 0.5, "No band was\ncomputable", ha="center", va="center", color=NOISE_COLOR)
        axr.axis("off")
    return fig
