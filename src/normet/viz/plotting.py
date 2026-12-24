"""Matplotlib-based plotting helpers for ``normet`` outputs."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..utils.logging import get_logger
from . import style as S
from .style import styled

log = get_logger(__name__)

__all__ = [
    "polar_plot",
    "wind_rose",
    "pollution_rose",
    "pdp_grid",
    "plot_anomaly_scores",
    "plot_attention_attribution",
    "plot_imputation",
    "decomposition_stack",
    "scm_dashboard",
    "normalise_plot",
    "plot_bayesian_scm",
    "time_series_plot",
    "cycle_profiles",
    "profile_axes",
    "plot_receptor_grid",
    "plot_trajectory_clusters",
    "plot_footprint_inversion",
    "plot_shapley_interactions",
    "plot_honest_did",
    "plot_policy_placebo_audit",
]

CYCLES: dict[str, tuple[str, list[int], list[str] | None, str]] = {
    "hour": ("hour", list(range(24)), None, "Hour of day"),
    "weekday": (
        "dayofweek",
        list(range(7)),
        ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
        "Day of week",
    ),
    "month": (
        "month",
        list(range(1, 13)),
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        "Month",
    ),
}


def _require_cols(
    df: pd.DataFrame, cols: Iterable[str], msg_fmt: str = "Column '{col}' not in df."
) -> None:
    for col in cols:
        if col not in df.columns:
            raise ValueError(msg_fmt.format(col=col))


def _ensure_fig_ax(
    ax: Any | None, figsize: tuple[float, float] = (8, 3), **subplot_kw: Any
) -> tuple[Any, Any]:
    if ax is not None:
        return ax.figure, ax
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize, layout="constrained", subplot_kw=subplot_kw or None)
    return fig, ax


def _setup_compass(ax: Any) -> None:
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_thetagrids([0, 90, 180, 270], ["N", "E", "S", "W"])
    ax.tick_params(axis="y", labelsize=S.SMALL_SIZE)
    ax.set_rlabel_position(112.5)
    ax.spines["polar"].set_linewidth(S.RC["axes.linewidth"])


def _finish_ts(ax: Any, idx: Any, title: str | None, ylabel: str | None, **legend_kw: Any) -> None:
    if title:
        ax.set_title(title)
    if ylabel:
        ax.set_ylabel(ylabel)
    if isinstance(idx, pd.DatetimeIndex) or pd.api.types.is_datetime64_any_dtype(idx):
        S.format_time_axis(ax)
    ax.margins(x=0)
    S.grid(ax)
    S.legend(ax, **legend_kw)


def _plot_scm_panels(
    a1: Any,
    a2: Any | None,
    synth: pd.DataFrame,
    cutoff_ts: pd.Timestamp,
    *,
    title: str,
    ylabel: str,
    obs_lbl: str,
    syn_lbl: str,
    band_lbl: str | None = None,
) -> None:
    dated = isinstance(synth.index, pd.DatetimeIndex)
    if band_lbl and {"synthetic_low", "synthetic_high"} <= set(synth.columns):
        a1.fill_between(
            synth.index,
            synth["synthetic_low"],
            synth["synthetic_high"],
            color=S.MODELLED,
            alpha=0.18,
            lw=0,
            label=band_lbl,
        )
    a1.plot(synth.index, synth["observed"], lw=1.2, label=obs_lbl, color=S.OBSERVED)
    a1.plot(synth.index, synth["synthetic"], lw=1.2, ls="--", label=syn_lbl, color=S.MODELLED)
    S.cutoff_line(a1, cutoff_ts)
    a1.set_title(title)
    a1.set_ylabel(ylabel)
    S.legend(a1)
    S.grid(a1)
    if dated and a2 is None:
        S.format_time_axis(a1)
    if a2 is not None:
        if band_lbl and {"effect_low", "effect_high"} <= set(synth.columns):
            a2.fill_between(
                synth.index,
                synth["effect_low"],
                synth["effect_high"],
                color=S.MODELLED,
                alpha=0.18,
                lw=0,
            )
        a2.plot(
            synth.index,
            synth["effect"],
            color=S.MODELLED,
            lw=1.2,
            label="Effect" if band_lbl else None,
        )
        S.zero_line(a2)
        S.cutoff_line(a2, cutoff_ts)
        a2.set_ylabel("Effect (observed − synthetic)")
        S.grid(a2)
        if dated:
            S.format_time_axis(a2)
        S.outer_ticks([a1, a2])


@styled
def polar_plot(
    df: pd.DataFrame,
    *,
    target: str,
    ws_col: str = "ws",
    wd_col: str = "wd",
    statistic: str = "mean",
    n_bins_ws: int = 8,
    n_bins_wd: int = 36,
    cmap: str = "viridis",
    title: str | None = None,
    ax: Any | None = None,
) -> Any:
    """Wind-direction × wind-speed concentration polar plot (openair style)."""
    import matplotlib.pyplot as plt

    _require_cols(df, (target, ws_col, wd_col))
    sub = df.loc[df[[target, ws_col, wd_col]].notna().all(axis=1), [target, ws_col, wd_col]].copy()
    if sub.empty:
        raise ValueError("No non-null rows for polar plot.")

    ws_max = float(np.nanpercentile(sub[ws_col], 99))
    ws_edges, wd_edges = (
        np.linspace(0.0, ws_max if ws_max > 0 else 1.0, n_bins_ws + 1),
        np.linspace(0.0, 360.0, n_bins_wd + 1),
    )
    sub["_ws_bin"] = pd.cut(sub[ws_col], bins=ws_edges, include_lowest=True)  # type: ignore[call-overload]
    sub["_wd_bin"] = pd.cut(sub[wd_col] % 360.0, bins=wd_edges, include_lowest=True)  # type: ignore[call-overload]
    grp = sub.groupby(["_wd_bin", "_ws_bin"], observed=True)[target]
    if statistic.startswith("p") and statistic[1:].isdigit():
        grid = grp.quantile(float(statistic[1:]) / 100.0).unstack()
    elif statistic in ("mean", "median", "max", "min", "sum", "std"):
        grid = grp.agg(statistic).unstack()
    else:
        raise ValueError(f"Unsupported statistic: {statistic}")

    Z = grid.reindex(
        index=pd.Index(sub["_wd_bin"].cat.categories),
        columns=pd.Index(sub["_ws_bin"].cat.categories),
    ).to_numpy(dtype=float, copy=True)  # pandas 3 (CoW) may hand back a read-only view
    Z[~np.isfinite(Z)] = np.nan
    Theta, R = np.meshgrid(np.deg2rad(wd_edges), ws_edges, indexing="ij")

    own_fig, fig = ax is None, None
    try:
        fig, ax = _ensure_fig_ax(ax, figsize=(4.4, 3.8), projection="polar")
        _setup_compass(ax)
        mesh = ax.pcolormesh(Theta, R, Z, cmap=cmap, shading="flat", rasterized=True)
        ax.grid(True, color="white", lw=0.4, alpha=0.6)
        if ax.figure is not None:
            S.colorbar(
                ax.figure,
                mesh,
                ax,
                label=f"{statistic} {S.formula(target)}",
                fraction=0.05,
                pad=0.1,
            )
        ax.set_title(title or f"{S.formula(target)} by wind direction and speed")
    except Exception:
        if own_fig and fig is not None:
            plt.close(fig)
        raise
    return ax


def _rose(
    ax: Any,
    direction: pd.Series,
    value: pd.Series,
    edges: np.ndarray,
    unit: str,
    n_sectors: int,
    cmap: str,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    width = 360.0 / n_sectors
    sector = np.floor(((direction.to_numpy(dtype=float) % 360.0) + width / 2) / width) % n_sectors
    klass = np.clip(
        np.searchsorted(edges, value.to_numpy(dtype=float), side="right") - 1, 0, len(edges) - 2
    )
    counts = np.zeros((n_sectors, len(edges) - 1))
    np.add.at(counts, (sector.astype(int), klass.astype(int)), 1)
    share = 100.0 * counts / max(1, counts.sum())
    theta, colors, bottom = (
        np.deg2rad(np.arange(n_sectors) * width),
        plt.get_cmap(cmap)(np.linspace(0.15, 0.95, len(edges) - 1)),
        np.zeros(n_sectors),
    )
    for k in range(len(edges) - 1):
        hi = f"{edges[k + 1]:.3g}" if np.isfinite(edges[k + 1]) else ""
        lbl = f"{edges[k]:.3g}–{hi} {unit}".strip() if hi else f"≥ {edges[k]:.3g} {unit}".strip()
        ax.bar(
            theta,
            share[:, k],
            width=np.deg2rad(width) * 0.9,
            bottom=bottom,
            color=colors[k],
            edgecolor="white",
            lw=0.3,
            label=lbl,
        )
        bottom += share[:, k]
    _setup_compass(ax)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_formatter(lambda v, _pos: f"{v:.0f}%")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.05, 1.0),
        fontsize=S.SMALL_SIZE,
        frameon=False,
        handlelength=1.0,
    )


def _class_edges(values: pd.Series, breaks: Iterable[float] | None, n: int = 5) -> np.ndarray:
    if breaks is not None:
        return np.append(np.asarray(sorted(float(b) for b in breaks)), np.inf)
    top = float(np.nanpercentile(values, 95)) if len(values) else 1.0
    step = float(10 ** np.floor(np.log10(max(top / n, 1e-9))))
    step *= next((m for m in (1, 2, 2.5, 5, 10) if step * m * n >= top), 1)
    return np.append(np.arange(n) * step, np.inf)


def _rose_chart(
    df: pd.DataFrame,
    val_col: str,
    wd_col: str,
    unit: str,
    n_sectors: int,
    breaks: Iterable[float] | None,
    cmap: str,
    title: str,
    empty_msg: str,
    ax: Any | None,
) -> Any:
    _require_cols(df, (val_col, wd_col))
    sub = df[[val_col, wd_col]].apply(pd.to_numeric, errors="coerce").dropna()
    if sub.empty:
        raise ValueError(empty_msg)
    _, ax = _ensure_fig_ax(ax, figsize=(4.4, 3.6), projection="polar")
    _rose(ax, sub[wd_col], sub[val_col], _class_edges(sub[val_col], breaks), unit, n_sectors, cmap)
    ax.set_title(title)
    return ax


@styled
def wind_rose(
    df: pd.DataFrame,
    *,
    ws_col: str = "ws",
    wd_col: str = "wd",
    n_sectors: int = 16,
    breaks: Iterable[float] | None = None,
    cmap: str = "viridis",
    title: str | None = None,
    ax: Any | None = None,
) -> Any:
    """Plot wind frequency by direction sector and wind-speed class."""
    return _rose_chart(
        df,
        ws_col,
        wd_col,
        "m/s",
        n_sectors,
        breaks,
        cmap,
        title or "Wind rose",
        "No rows with both wind speed and direction.",
        ax,
    )


@styled
def pollution_rose(
    df: pd.DataFrame,
    *,
    target: str,
    wd_col: str = "wd",
    n_sectors: int = 16,
    breaks: Iterable[float] | None = None,
    cmap: str = "magma_r",
    title: str | None = None,
    ax: Any | None = None,
) -> Any:
    """Plot wind direction frequency stacked by concentration classes of ``target``."""
    return _rose_chart(
        df,
        target,
        wd_col,
        "",
        n_sectors,
        breaks,
        cmap,
        title or f"{S.formula(target)} by wind direction",
        f"No rows with both {target} and wind direction.",
        ax,
    )


def _decile_rug(ax: Any, values: pd.Series) -> None:
    v = pd.to_numeric(values, errors="coerce").dropna()
    if not v.empty:
        deciles = np.unique(np.percentile(v, np.arange(10, 100, 10)))
        # TICKUP (marker=2) draws inward ticks strictly inside the bottom spine so they
        # never masquerade as outward x-axis tick marks.
        ax.plot(
            deciles,
            np.zeros_like(deciles),
            marker=2,
            linestyle="none",
            transform=ax.get_xaxis_transform(),
            color=S.NEUTRAL,
            alpha=0.65,
            ms=4.5,
            mew=0.75,
            clip_on=True,
            zorder=3,
        )


def _format_pdp_xaxis(ax: Any, var: str, x: np.ndarray) -> None:
    """Format a PDP panel's x-axis ticks cleanly without collisions or raw Unix seconds."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, ScalarFormatter

    fin = x[np.isfinite(x)]
    if fin.size == 0:
        return
    lo, hi = float(np.min(fin)), float(np.max(fin))
    span = hi - lo
    key = str(var).strip().lower()

    # 1. Unix-epoch timestamp column (e.g., date_unix): show readable dates instead of 1.58e9 collisions.
    if (key == "date_unix" or "unix" in key) and lo >= 1e8 and hi <= 5e9:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        fmt = "%Y-%m" if span > 45 * 86400 else "%m-%d"

        def _fmt_unix(val: float, _pos: Any = None, _fmt: str = fmt) -> str:
            try:
                return pd.to_datetime(val, unit="s", utc=True).strftime(_fmt)
            except Exception:
                return f"{val:g}"

        ax.xaxis.set_major_formatter(FuncFormatter(_fmt_unix))
        return

    # 2. Calendar weekday (0..6 or 1..7)
    if key in {"weekday", "day_of_week", "dow"} and span <= 7.5 and lo >= -0.5 and hi <= 7.5:
        names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        base = 1 if lo >= 0.5 else 0
        ticks = [base + i for i in range(7) if lo - 0.1 <= base + i <= hi + 0.1]
        if ticks:
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(
                FuncFormatter(
                    lambda v, _p=None, b=base: (
                        names[int(round(v)) - b] if 0 <= int(round(v)) - b < 7 else f"{v:g}"
                    )
                )
            )
            return

    # 3. Hour of day (0..23)
    if key == "hour" and lo >= -0.5 and hi <= 24.5:
        ticks = [h for h in (0, 6, 12, 18, 23) if lo - 0.1 <= h <= hi + 0.1]
        if len(ticks) >= 2:
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p=None: f"{int(round(v))}"))
            return

    # 4. Month of year (1..12)
    if key == "month" and lo >= 0.5 and hi <= 12.5:
        months = [
            "Jan",
            "Feb",
            "Mar",
            "Apr",
            "May",
            "Jun",
            "Jul",
            "Aug",
            "Sep",
            "Oct",
            "Nov",
            "Dec",
        ]
        ticks = [m for m in (1, 4, 7, 10) if lo - 0.1 <= m <= hi + 0.1]
        if len(ticks) >= 2:
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(
                FuncFormatter(
                    lambda v, _p=None: (
                        months[int(round(v)) - 1] if 1 <= int(round(v)) <= 12 else f"{v:g}"
                    )
                )
            )
            return

    # 5. Wind direction (0..360 deg)
    if (
        key in {"wd", "wind_direction", "winddir", "wdir"}
        and lo >= -5.0
        and hi <= 365.0
        and span > 90.0
    ):
        ticks = [d for d in (0, 90, 180, 270, 360) if lo - 10 <= d <= hi + 10]
        if len(ticks) >= 3:
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p=None: f"{int(round(v))}°"))
            return

    # 6. General continuous or integer variables: 3-5 clean ticks to prevent multi-column crowding,
    #    and use clean math-text scientific notation for very large/small magnitudes.
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3, steps=[1, 2, 2.5, 5, 10]))
    peak = max(abs(lo), abs(hi))
    if peak >= 1e4 or (0 < peak < 1e-2):
        sf = ScalarFormatter(useMathText=True)
        sf.set_useOffset(False)
        sf.set_powerlimits((-2, 4))
        ax.xaxis.set_major_formatter(sf)


@styled
def pdp_grid(
    pdp_df: pd.DataFrame,
    *,
    cols: int = 3,
    sharey: bool = False,
    figsize_per: tuple[float, float] = (3.2, 2.2),
    title: str | None = None,
    ylabel: str | None = "Partial dependence",
    data: pd.DataFrame | None = None,
) -> Any:
    """Faceted grid of partial-dependence curves from :func:`normet.pdp`."""
    import matplotlib.pyplot as plt

    _require_cols(pdp_df, ("variable", "value", "pdp_mean"), "`pdp_df` missing column '{col}'.")
    variables = list(pdp_df["variable"].drop_duplicates())
    n = len(variables)
    if n == 0:
        raise ValueError("No variables in pdp_df.")
    cols, rows = max(1, min(cols, n)), (n + max(1, min(cols, n)) - 1) // max(1, min(cols, n))
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(figsize_per[0] * cols, figsize_per[1] * rows),
        sharey=sharey,
        squeeze=False,
        layout="constrained",
    )
    for k, var in enumerate(variables):
        ax = axes[k // cols, k % cols]
        sub = pdp_df[pdp_df["variable"] == var].copy()
        sub["_x_num"] = pd.to_numeric(sub["value"], errors="coerce")
        sub = sub.sort_values("_x_num")
        x = sub["_x_num"].to_numpy(dtype=float)
        fin = x[np.isfinite(x)]
        # Use rtol=0 so large floats (e.g. atmos_pres ~ 1e5, ssrd ~ 1e6, date_unix ~ 1.5e9)
        # are never misclassified as discrete integers.
        discrete = (
            0 < len(fin) <= 31
            and bool(np.all(np.isfinite(x)))
            and bool(np.allclose(x, np.round(x), rtol=0.0, atol=1e-6))
            and float(np.max(fin) - np.min(fin)) <= 31.0
        )
        lo = hi = None
        if {"pdp_lower", "pdp_upper"} <= set(sub.columns) and bool(
            (sub["pdp_lower"].notna() & sub["pdp_upper"].notna()).any()
        ):
            lo, hi = (
                pd.to_numeric(sub["pdp_lower"], errors="coerce"),
                pd.to_numeric(sub["pdp_upper"], errors="coerce"),
            )
        elif "pdp_std" in sub.columns and sub["pdp_std"].notna().any():
            lo, hi = sub["pdp_mean"] - sub["pdp_std"], sub["pdp_mean"] + sub["pdp_std"]
        if lo is not None and hi is not None:
            ax.fill_between(
                x, lo, hi, color=S.COMPONENT, alpha=0.15, lw=0, step="mid" if discrete else None
            )
        ax.plot(
            x,
            sub["pdp_mean"],
            lw=1.4,
            color=S.COMPONENT,
            drawstyle="steps-mid" if discrete else "default",
            marker="o" if discrete else None,
            ms=2.2,
        )
        if data is not None and var in data.columns:
            _decile_rug(ax, data[var])
        ax.set_xlabel(S.formula(str(var)))
        ax.margins(x=0.02 if discrete else 0)
        _format_pdp_xaxis(ax, str(var), x)
        S.grid(ax)
    for k in range(n, rows * cols):
        axes[k // cols, k % cols].set_visible(False)
    if ylabel:
        fig.supylabel(S.formula(ylabel))
    if title:
        fig.suptitle(S.formula(title))
    return fig


@styled
def decomposition_stack(
    decomp_df: pd.DataFrame,
    *,
    observed_col: str = "observed",
    exclude: Iterable[str] | None = None,
    cmap: str = "tab20",
    title: str | None = None,
    ax: Any | None = None,
) -> Any:
    """Stacked-area visualisation of meteorological or emission decomposition output."""
    _require_cols(decomp_df, (observed_col,), "`{col}` not in decomp_df.")
    if exclude is not None:
        excl = set(exclude)
        contrib_cols = [
            c
            for c in decomp_df.columns
            if c not in excl and pd.api.types.is_numeric_dtype(decomp_df[c])
        ]
    else:
        is_emi = "emi_total" in decomp_df.columns and "met_total" not in decomp_df.columns
        excl = {
            "observed",
            "model_pred",
            "predicted",
            "residual",
            "base",
            "met_total",
            "met_explained",
            observed_col,
        } | ({"emi_total"} if is_emi else set())
        contrib_cols = [
            c
            for c in decomp_df.columns
            if c not in excl
            and not str(c).endswith(("_se", "_ci_low", "_ci_high", "_factor"))
            and not (is_emi and (str(c).endswith("_main") or ":" in str(c)))
            and pd.api.types.is_numeric_dtype(decomp_df[c])
        ]
    if not contrib_cols:
        raise ValueError("No contribution columns found to stack.")
    _, ax = _ensure_fig_ax(ax, figsize=(8, 3))
    idx = decomp_df.index
    Y_clean = np.where(np.isfinite(Y := decomp_df[contrib_cols].to_numpy(dtype=float).T), Y, 0.0)
    colours = [S.PALETTE[i % len(S.PALETTE)] for i in range(len(contrib_cols))]

    if float(np.min(Y_clean)) < 0.0:
        pos_cum, neg_cum = np.zeros(len(idx)), np.zeros(len(idx))
        for col, row, colour in zip(contrib_cols, Y_clean, colours, strict=True):
            pos, neg = np.clip(row, 0.0, None), np.clip(row, None, 0.0)
            has_pos, has_neg = bool(np.any(pos > 0.0)), bool(np.any(neg < 0.0))
            if has_pos or not has_neg:
                ax.fill_between(
                    idx, pos_cum, pos_cum + pos, color=colour, alpha=0.85, lw=0, label=col
                )
            if has_neg:
                ax.fill_between(
                    idx,
                    neg_cum + neg,
                    neg_cum,
                    color=colour,
                    alpha=0.85,
                    lw=0,
                    label=None if has_pos else col,
                )
            pos_cum, neg_cum = pos_cum + pos, neg_cum + neg
        S.zero_line(ax)
    else:
        ax.stackplot(idx, Y_clean, labels=contrib_cols, colors=colours, alpha=0.85, lw=0)

    ax.plot(idx, decomp_df[observed_col].to_numpy(), color=S.INK, lw=0.8, label=observed_col)
    _finish_ts(
        ax,
        idx,
        title or "Decomposition",
        "Contribution",
        loc="upper right",
        ncols=min(4, len(contrib_cols) + 1),
    )
    return ax


@styled
def scm_dashboard(
    scm_result: Any,
    *,
    cutoff_date: str,
    diagnostics: dict | None = None,
    title: str = "SCM dashboard",
    ylabel: str = "Outcome",
) -> Any:
    """Three-panel summary of a synthetic-control fit (series, effect, top donors)."""
    import matplotlib.pyplot as plt

    synth = (
        scm_result
        if isinstance(scm_result, pd.DataFrame)
        else (scm_result.get("synthetic") if hasattr(scm_result, "get") else None)
    )
    weights = (
        None
        if isinstance(scm_result, pd.DataFrame)
        else (scm_result.get("weights") if hasattr(scm_result, "get") else None)
    )
    if synth is None or "effect" not in synth.columns:
        raise ValueError("`scm_result` must have a synthetic DataFrame with 'effect'.")

    fig = plt.figure(figsize=(8, 6), layout="constrained")
    gs = fig.add_gridspec(3, 1, height_ratios=[3, 2, 2])
    a1, a2, a3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    a2.sharex(a1)
    _plot_scm_panels(
        a1,
        a2,
        synth,
        pd.to_datetime(cutoff_date),
        title=title,
        ylabel=ylabel,
        obs_lbl="observed",
        syn_lbl="synthetic",
    )

    if diagnostics and diagnostics.get("top_donors"):
        td = diagnostics["top_donors"]
        a3.barh(
            [str(n) for n, _ in td][::-1],
            [float(v) for _, v in td][::-1],
            color=S.NEUTRAL,
            height=0.6,
        )
        a3.set_title(
            f"Top donors  |  HHI={diagnostics.get('hhi', float('nan')):.3f}  |  effective_N={diagnostics.get('effective_n_donors', float('nan')):.1f}"
        )
        a3.set_xlabel("weight")
        S.grid(a3, axis="x")
    elif weights is not None and len(weights) > 0:
        w = weights.sort_values(ascending=False).head(10)[::-1]
        a3.barh([str(i) for i in w.index], w.values, color=S.NEUTRAL, height=0.6)
        a3.set_title("Top donor weights")
        a3.set_xlabel("weight")
        S.grid(a3, axis="x")
    else:
        a3.text(0.5, 0.5, "No donor weights available", ha="center", va="center", color=S.NEUTRAL)
        a3.axis("off")
    return fig


@styled
def normalise_plot(
    result_df: pd.DataFrame,
    *,
    observed_col: str = "observed",
    normalised_col: str = "normalised",
    ci_low: str | None = None,
    ci_high: str | None = None,
    resample: str | None = None,
    title: str | None = None,
    ylabel: str = "Concentration",
    ax: Any | None = None,
) -> Any:
    """Plot observed vs. normalised (deweathered) time series with optional uncertainty band."""
    _require_cols(
        result_df, (observed_col, normalised_col), "Column '{col}' not found in result_df."
    )
    df = result_df.resample(resample).mean(numeric_only=True) if resample else result_df.copy()
    _, ax = _ensure_fig_ax(ax, figsize=(8, 3))
    S.line(
        ax,
        df.index,
        df[observed_col],
        color=S.OBSERVED,
        alpha=0.55 if len(df) > 1500 else 0.8,
        label="Observed",
    )
    if ci_low and ci_high and ci_low in df.columns and ci_high in df.columns:
        S.band(ax, df.index, df[ci_low], df[ci_high], color=S.MODELLED, label="Uncertainty band")
    S.line(
        ax,
        df.index,
        df[normalised_col],
        emphasis=True,
        color=S.MODELLED,
        label="Normalised (deweathered)",
    )
    _finish_ts(
        ax,
        df.index,
        title or "Observed vs. Normalised concentration",
        ylabel,
        loc="upper right",
        ncols=3,
    )
    return ax


@styled
def plot_bayesian_scm(
    result: Any,
    *,
    cutoff_date: str,
    ci_level: float = 0.95,
    title: str = "Bayesian SCM",
    ax: Any | None = None,
) -> Any:
    """Plot a Bayesian SCM fit with posterior credible bands."""
    import matplotlib.pyplot as plt

    synth = (
        result
        if isinstance(result, pd.DataFrame)
        else (result.get("synthetic") if hasattr(result, "get") else None)
    )
    if synth is None or not isinstance(synth, pd.DataFrame):
        raise ValueError("`result['synthetic']` must be a pandas DataFrame.")
    _require_cols(
        synth,
        ("observed", "synthetic", "effect"),
        "'synthetic' DataFrame is missing column '{col}'.",
    )
    fig, a1, a2 = (
        (ax.figure, ax, None)
        if ax is not None
        else (lambda fa: (fa[0], fa[1][0], fa[1][1]))(
            plt.subplots(2, 1, figsize=(8, 5), sharex=True, layout="constrained")
        )
    )
    _plot_scm_panels(
        a1,
        a2,
        synth,
        pd.to_datetime(cutoff_date),
        title=title,
        ylabel="Outcome",
        obs_lbl="Observed",
        syn_lbl="Synthetic (posterior mean)",
        band_lbl=f"{int(ci_level * 100)}% credible band",
    )
    return fig


@styled
def plot_anomaly_scores(
    df: pd.DataFrame,
    scores: pd.Series,
    *,
    value_col: str = "value",
    events: pd.DataFrame | None = None,
    threshold: float = 3.0,
    axes: Sequence[Any] | None = None,
) -> tuple[Any, Any]:
    """Plot a series above its anomaly scores, shading the detected ``events``."""
    import matplotlib.pyplot as plt

    from ..world_model._common import _ensure_datetime_frame

    df_s = _ensure_datetime_frame(df)
    if value_col not in df_s.columns:
        raise KeyError(f"Column {value_col!r} not found in `df`.")
    sc = (
        scores.reindex(df_s.index)
        if isinstance(scores.index, pd.DatetimeIndex)
        else pd.Series(scores.to_numpy(dtype=float), index=df_s.index)
    )
    if axes is None:
        fig, ax_arr = plt.subplots(2, 1, figsize=(8.0, 4.8), sharex=True)
    else:
        if len(axes) != 2:
            raise ValueError("`axes` must be a pair of (top_ax, bottom_ax).")
        ax_arr, fig = list(axes), axes[0].figure

    ax_top, ax_bot = ax_arr[0], ax_arr[1]
    ax_top.plot(
        df_s.index, pd.to_numeric(df_s[value_col], errors="coerce"), color=S.OBSERVED, linewidth=1.2
    )
    ax_top.set(ylabel=S.formula(value_col), title="Anomaly detection")
    ax_bot.plot(
        sc.index,
        sc.to_numpy(dtype=float),
        color=S.MODELLED,
        linewidth=1.2,
        label="Anomaly score",
    )
    ax_bot.axhline(
        float(threshold),
        color=S.REFERENCE,
        linestyle=":",
        linewidth=1.1,
        label=f"Threshold ({threshold:.1f})",
    )
    ax_bot.set_ylabel("Score")
    ax_bot.legend(frameon=False)
    if events is not None and not events.empty:
        for _, row in events.iterrows():
            ax_top.axvspan(row["start"], row["end"], color=S.MODELLED, alpha=0.14)
            ax_bot.axvspan(row["start"], row["end"], color=S.MODELLED, alpha=0.14)
    S.outer_ticks(ax_arr)
    S.format_time_axis(ax_bot)
    return fig, ax_arr


@styled
def time_series_plot(
    df: pd.DataFrame,
    target: str,
    *,
    ci_low: str | None = None,
    ci_high: str | None = None,
    resample: str | None = None,
    title: str | None = None,
    ylabel: str | None = None,
    color: str = S.OBSERVED,
    ax: Any | None = None,
) -> Any:
    """Plot a generic time series with optional uncertainty band."""
    _require_cols(df, (target,), "Column '{col}' not found in DataFrame.")
    df_plot = df.resample(resample).mean(numeric_only=True) if resample else df.copy()
    _, ax = _ensure_fig_ax(ax, figsize=(8, 3))
    if ci_low and ci_high and ci_low in df_plot.columns and ci_high in df_plot.columns:
        S.band(
            ax,
            df_plot.index,
            df_plot[ci_low],
            df_plot[ci_high],
            color=color,
            label="Uncertainty band",
        )
    S.line(ax, df_plot.index, df_plot[target], color=color, label=S.formula(target))
    _finish_ts(
        ax,
        df_plot.index,
        title or f"Time series of {S.formula(target)}",
        ylabel or S.formula(target),
        loc="upper right",
    )
    return ax


def usable_cycles(index: Any) -> list[str]:
    """Return which cycles (``hour``, ``weekday``, ``month``) ``index`` can display."""
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 3:
        return []
    idx = index.sort_values()
    step, span = (
        float(np.median(np.diff(idx.as_unit("ns").asi8))) / 1e9,
        float((idx[-1] - idx[0]).total_seconds()),
    )
    return [
        c
        for c, ok in (
            ("hour", step < 86400 * 0.99),
            ("weekday", step < 7 * 86400 * 0.99),
            ("month", span >= 60 * 86400),
        )
        if ok
    ]


def profile_axes(
    ax: Any,
    series: pd.Series,
    cycle: str,
    *,
    color: str = S.OBSERVED,
    label: str | None = None,
    band: str = "ci",
    emphasis: bool = False,
) -> pd.DataFrame:
    """Plot a series' mean over ``hour``, ``weekday``, or ``month`` with CI/IQR band."""
    attr, bins, names, xlabel = CYCLES[cycle]
    s = pd.Series(np.asarray(series, dtype=float), index=series.index).dropna()
    g = s.groupby(getattr(s.index, attr))
    prof = pd.DataFrame({"mean": g.mean(), "n": g.size()})
    if band == "iqr":
        prof["low"], prof["high"] = g.quantile(0.25), g.quantile(0.75)
    elif band == "ci":
        se = g.std() / np.sqrt(prof["n"].clip(lower=1))
        prof["low"], prof["high"] = prof["mean"] - 1.96 * se, prof["mean"] + 1.96 * se
    prof, x = prof.reindex(bins), np.asarray(bins)
    if band in ("ci", "iqr"):
        ax.fill_between(x, prof["low"], prof["high"], color=color, alpha=0.18, lw=0)
    ax.plot(
        x, prof["mean"], color=color, lw=1.4 if emphasis else 1.1, marker="o", ms=2.2, label=label
    )
    ax.set_xlabel(xlabel)
    if cycle == "weekday" and names is not None:
        ax.set_xticks(x, names)
    elif cycle == "month":
        ax.set_xticks(x, [str(m) for m in bins])
    else:
        ax.set_xticks([0, 6, 12, 18, 23])
    ax.set_xlim(x[0] - 0.4, x[-1] + 0.4)
    S.grid(ax)
    return prof


@styled
def cycle_profiles(
    df: pd.DataFrame,
    columns: Iterable[str],
    *,
    labels: Iterable[str] | None = None,
    colors: Iterable[str] | None = None,
    cycles: Iterable[str] | None = None,
    band: str = "ci",
    ylabel: str | None = None,
    axes: Any | None = None,
) -> Any:
    """Plot diurnal, weekly, and seasonal cycle profiles side by side."""
    import matplotlib.pyplot as plt

    d = df.set_index(pd.to_datetime(df["date"])) if "date" in df.columns else df
    cols, cs = list(columns), list(colors) if colors is not None else S.PALETTE
    names = list(labels) if labels is not None else cols
    which = list(cycles) if cycles is not None else usable_cycles(d.index)
    if not which:
        raise ValueError("No cycle to draw: the record needs a time index.")
    if axes is None:
        fig, grid_ax = plt.subplots(
            1,
            len(which),
            figsize=(2.6 * len(which) + 0.4, 2.4),
            layout="constrained",
            squeeze=False,
        )
        axes = list(grid_ax.ravel())
    else:
        axes, fig = list(axes), list(axes)[0].figure
    for ax, cycle in zip(axes, which, strict=False):
        for i, (col, name) in enumerate(zip(cols, names, strict=False)):
            profile_axes(
                ax,
                d[col],
                cycle,
                color=cs[i % len(cs)],
                label=name,
                band=band,
                emphasis=i == len(cols) - 1,
            )
    if ylabel:
        axes[0].set_ylabel(ylabel)
    if len(cols) > 1:
        S.legend(axes[0], loc="best")
    return fig


@styled
def plot_attention_attribution(
    attribution: dict[str, Any],
    *,
    top_k: int = 12,
    title: str | None = None,
    figsize: tuple[float, float] = (9.5, 3.6),
) -> Any:
    """Two-panel visualisation of Chronos white-box attention attribution."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    if not isinstance(attribution, dict):
        raise ValueError("`attribution` must be a dict returned by chronos_attention_attribution.")
    for key in ("group_weights", "time_weights"):
        if key not in attribution:
            raise ValueError(f"`attribution` missing key '{key}'.")
    gw_all = attribution["group_weights"]
    if not isinstance(gw_all, pd.DataFrame) or gw_all.empty:
        raise ValueError("`attribution['group_weights']` must be a non-empty DataFrame.")
    _require_cols(gw_all, ("variable", "role", "share"), "`group_weights` missing column '{col}'.")

    gw = gw_all.sort_values("share", ascending=False).head(max(1, int(top_k))).iloc[::-1]
    role_colors = {"target": S.OBSERVED, "known_future": S.COMPONENT, "past_only": S.MODELLED}
    role_labels = {
        "target": "Target (self)",
        "known_future": "Known future",
        "past_only": "Past only",
    }
    fig, (ax_g, ax_t) = plt.subplots(1, 2, figsize=figsize, layout="constrained")
    ax_g.barh(
        gw["variable"].astype(str),
        gw["share"].to_numpy(dtype=float) * 100.0,
        color=[role_colors.get(str(r), S.NEUTRAL) for r in gw["role"]],
        height=0.65,
    )
    ax_g.set_xlabel("Forecast-patch attention share (%)")
    ax_g.tick_params(axis="y", length=0)
    S.grid(ax_g, axis="x")
    present = [
        r for r in ("target", "known_future", "past_only") if r in set(gw["role"].astype(str))
    ]
    if len(present) > 1:
        ax_g.legend(
            handles=[Patch(facecolor=role_colors[r], label=role_labels[r]) for r in present],
            loc="lower right",
            frameon=False,
        )
    ax_g.set_title(
        f"Variable attribution (self {100.0 * float(attribution['target_self_share']):.1f}%, cov {100.0 * float(attribution['covariate_share']):.1f}%)"
        if {"target_self_share", "covariate_share"} <= set(attribution)
        else "Variable attribution"
    )

    tw = attribution["time_weights"]
    if isinstance(tw, pd.DataFrame) and not tw.empty and "share" in tw.columns:
        y = tw["share"].to_numpy(dtype=float) * 100.0
        if "date" in tw.columns and bool(tw["date"].notna().any()):
            x_t: np.ndarray[Any, Any] = pd.to_datetime(tw["date"]).to_numpy()
            S.format_time_axis(ax_t)
        else:
            x_t = (
                pd.to_numeric(tw["patch_idx"], errors="coerce").to_numpy(dtype=float)
                if "patch_idx" in tw.columns
                else np.arange(len(tw), dtype=float)
            )
            ax_t.set_xlabel("Context patch")
        ax_t.fill_between(x_t, 0.0, y, color=S.COMPONENT, alpha=0.15, lw=0)
        ax_t.plot(x_t, y, color=S.COMPONENT, lw=1.3)
        ax_t.set_ylabel("Temporal attention share (%)")
        ax_t.set_title("Context lag profile")
        ax_t.margins(x=0)
        S.grid(ax_t)
    else:
        ax_t.text(0.5, 0.5, "No context patches", ha="center", va="center", color=S.NEUTRAL)
        ax_t.axis("off")
    if title:
        fig.suptitle(title)
    return fig


@styled
def plot_imputation(
    impute_df: pd.DataFrame,
    *,
    title: str | None = None,
    ylabel: str = "Value",
    ax: Any | None = None,
) -> Any:
    """Plot observed values alongside imputed gaps and predictive intervals."""
    _require_cols(
        impute_df, ("observed", "imputed", "is_imputed"), "`impute_df` missing column '{col}'."
    )
    x_raw = pd.to_datetime(impute_df["date"]) if "date" in impute_df.columns else impute_df.index
    x_vals = x_raw.to_numpy()
    obs, imp = (
        pd.to_numeric(impute_df[c], errors="coerce").to_numpy(dtype=float)
        for c in ("observed", "imputed")
    )
    mask = impute_df["is_imputed"].fillna(False).to_numpy(dtype=bool)
    has_band = (
        {"lower", "upper"} <= set(impute_df.columns)
        and bool(mask.any())
        and bool(
            (
                pd.to_numeric(impute_df.loc[mask, "lower"], errors="coerce").notna()
                & pd.to_numeric(impute_df.loc[mask, "upper"], errors="coerce").notna()
            ).any()
        )
    )
    lo = (
        pd.to_numeric(impute_df["lower"], errors="coerce").to_numpy(dtype=float)
        if has_band
        else None
    )
    hi = (
        pd.to_numeric(impute_df["upper"], errors="coerce").to_numpy(dtype=float)
        if has_band
        else None
    )
    fig, ax = _ensure_fig_ax(ax, figsize=(8, 3.2))
    ax.plot(x_vals, obs, lw=0.9, color=S.OBSERVED, label="Observed")

    edges = np.diff(np.concatenate(([False], mask, [False])).astype(int))
    band_labeled = False
    for idx_r, (s, e) in enumerate(
        zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
    ):
        seg_s, seg_e, single = max(0, s - 1), min(len(mask), e + 1), (e - s) == 1
        y_seg = np.where(np.isfinite(imp[seg_s:seg_e]), imp[seg_s:seg_e], obs[seg_s:seg_e])
        if single:
            ax.axvline(x_vals[s], color=S.MODELLED, alpha=0.22, lw=1.0)
        else:
            ax.axvspan(x_vals[s], x_vals[e - 1], color=S.MODELLED, alpha=0.08, lw=0)
        ax.plot(
            x_vals[seg_s:seg_e],
            y_seg,
            lw=1.3,
            color=S.MODELLED,
            marker="o" if single else None,
            ms=3.2,
            label="Imputed" if idx_r == 0 else None,
        )
        if lo is not None and hi is not None:
            lbl = None if band_labeled else "Predictive interval"
            if single and np.isfinite(lo[s]) and np.isfinite(hi[s]):
                ax.vlines(x_vals[s], lo[s], hi[s], color=S.MODELLED, alpha=0.45, lw=2.0, label=lbl)
                band_labeled = True
            elif not single:
                ax.fill_between(
                    x_vals[s:e], lo[s:e], hi[s:e], color=S.MODELLED, alpha=0.22, lw=0, label=lbl
                )
                band_labeled = True
    _finish_ts(ax, x_raw, title, ylabel, loc="best")
    return fig


@styled
def plot_receptor_grid(
    grid: Any,
    *,
    weighted: bool = True,
    cmap: str = "magma_r",
    regions: dict[str, Any] | None = None,
    title: str | None = None,
    ax: Any | None = None,
) -> Any:
    """Visualise a gridded trajectory receptor map (WPSCF / WCWT)."""
    from matplotlib.patches import Rectangle

    from ..io.trajectory import _is_bbox, _lon_segments

    fig, ax = _ensure_fig_ax(ax, figsize=(6.2, 4.4))
    mesh = ax.pcolormesh(
        grid.lon_edges,
        grid.lat_edges,
        np.asarray(grid.weighted if weighted else grid.field, dtype=float),
        cmap=cmap,
        shading="flat",
        rasterized=True,
    )
    S.colorbar(
        fig,
        mesh,
        ax,
        label="Weighted probability" if grid.method == "wpscf" else "Weighted concentration",
    )
    ax.plot(
        grid.receptor_lon,
        grid.receptor_lat,
        marker="*",
        ms=10,
        mfc="white",
        mec=S.INK,
        mew=0.9,
        zorder=5,
        label="Receptor",
    )
    for name, region in (regions or {}).items():
        if _is_bbox(region):
            x0, y0, x1, y1 = (float(v) for v in region)
            for seg_idx, (lo, hi) in enumerate(_lon_segments(x0, x1)):
                ax.add_patch(
                    Rectangle(
                        (lo, y0), hi - lo, y1 - y0, fill=False, ec=S.INK, lw=1.0, ls="--", zorder=4
                    )
                )
                if seg_idx == 0:
                    ax.text(
                        0.5 * (lo + hi),
                        0.5 * (y0 + y1),
                        str(name),
                        ha="center",
                        va="center",
                        fontsize=S.SMALL_SIZE,
                        color=S.INK,
                        zorder=4,
                    )
        else:
            for geom in getattr(region, "geoms", [region]):
                if hasattr(geom, "exterior"):
                    ax.plot(*geom.exterior.xy, color=S.INK, lw=1.0, ls="--", zorder=4)
            if (c_pt := getattr(region, "centroid", None)) is not None:
                ax.text(
                    float(c_pt.x),
                    float(c_pt.y),
                    str(name),
                    ha="center",
                    va="center",
                    fontsize=S.SMALL_SIZE,
                    color=S.INK,
                    zorder=4,
                )

    mean_lat = float(np.mean(grid.lat_centers)) if len(grid.lat_centers) else 0.0
    ax.set_aspect(1.0 / max(float(np.cos(np.radians(mean_lat))), 0.15))
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.set_title(
        title
        or f"{grid.method.upper()} transport source map ({grid.n_matched_trajectories} trajectories)"
    )
    S.grid(ax)
    return fig


@styled
def plot_trajectory_clusters(
    clusters: Any,
    *,
    show_tsv: bool = False,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
) -> Any:
    """Visualise clustered back-trajectory centroids alongside height or TSV curve."""
    import matplotlib.pyplot as plt

    fig, (ax_map, ax_r) = plt.subplots(1, 2, figsize=figsize or (9.4, 3.8), layout="constrained")
    cents, summ = clusters.centroids, clusters.summary.set_index("cluster")
    has_target = "target_mean" in summ.columns
    for idx_c, cid in enumerate(sorted(cents["cluster"].unique())):
        sub = cents[cents["cluster"] == cid].sort_values("age_h", ascending=False)
        color, freq = S.PALETTE[idx_c % len(S.PALETTE)], float(sub["freq"].iloc[0])
        lbl = f"C{int(cid)} ({100.0 * freq:.1f}%)" + (
            f" [{summ.loc[cid, 'target_mean']:.1f}]"
            if has_target and np.isfinite(summ.loc[cid, "target_mean"])
            else ""
        )
        ax_map.plot(sub["lon"], sub["lat"], color=color, lw=1.2 + 2.0 * freq, label=lbl)
        ax_map.plot(sub["lon"].iloc[-1], sub["lat"].iloc[-1], "o", ms=4, color=color)
        if not show_tsv:
            ax_r.plot(sub["age_h"], sub["height"], color=color, lw=1.4, label=f"C{int(cid)}")

    at0 = cents[cents["age_h"] == 0.0]
    lat0, lon0 = (
        (float(at0["lat"].median()), float(at0["lon"].median()))
        if not at0.empty
        else (float(cents["lat"].iloc[0]), float(cents["lon"].iloc[0]))
    )
    ax_map.plot(lon0, lat0, marker="*", ms=10, mfc="white", mec=S.INK, mew=0.9, zorder=5)
    ax_map.set_aspect(1.0 / max(float(np.cos(np.radians(lat0))), 0.15))
    ax_map.set(
        xlabel="Longitude (°)",
        ylabel="Latitude (°)",
        title=f"Cluster centroids (k={clusters.n_clusters})",
    )
    S.grid(ax_map)
    S.legend(ax_map, loc="best")
    if show_tsv:
        ax_r.plot(
            clusters.tsv["k"], clusters.tsv["tsv"], marker="o", ms=4, color=S.COMPONENT, lw=1.5
        )
        ax_r.axvline(clusters.n_clusters, color=S.INK, lw=0.9, ls="--")
        ax_r.set(
            xlabel="Number of clusters (k)",
            ylabel="Total spatial variance",
            title="TSV elbow diagnostic",
        )
    else:
        ax_r.set(
            xlabel="Trajectory age (h)",
            ylabel="Altitude (m AGL)",
            title="Vertical transport profile",
        )
    S.grid(ax_r)
    if title:
        fig.suptitle(title)
    return fig


@styled
def plot_footprint_inversion(
    inv: Any, *, title: str | None = None, figsize: tuple[float, float] = (9.2, 3.6)
) -> Any:
    """Visualise region source-footprint inversion estimates and time series."""
    import matplotlib.pyplot as plt

    reg = inv.regions.sort_values("mean_contribution", ascending=True).reset_index(drop=True)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=figsize, layout="constrained")
    y_pos, contrib = np.arange(len(reg)), reg["mean_contribution"].to_numpy(dtype=float)
    bars = ax_l.barh(y_pos, contrib, color=S.COMPONENT, height=0.62)
    ax_l.set_yticks(y_pos, reg["region"].astype(str))
    if {"beta_ci_low", "beta_ci_high"} <= set(reg.columns) and reg["beta_ci_low"].notna().any():
        fp = reg["mean_footprint"].to_numpy(dtype=float)
        ax_l.errorbar(
            contrib,
            y_pos,
            xerr=np.vstack(
                [
                    np.maximum(0.0, contrib - reg["beta_ci_low"].to_numpy(dtype=float) * fp),
                    np.maximum(0.0, reg["beta_ci_high"].to_numpy(dtype=float) * fp - contrib),
                ]
            ),
            fmt="none",
            ecolor=S.INK,
            elinewidth=1.0,
            capsize=2.5,
        )
    for bar, share in zip(bars, reg["share_of_transport"], strict=True):
        if np.isfinite(share):
            ax_l.text(
                bar.get_width(),
                bar.get_y() + bar.get_height() / 2.0,
                f" {100.0 * float(share):.1f}%",
                va="center",
                ha="left",
                fontsize=S.SMALL_SIZE,
                color=S.INK,
            )
    ax_l.set(
        xlabel="Mean contribution",
        title=f"Region contributions (R²={inv.r2:.2f}, RMSE={inv.rmse:.2f})",
    )
    ax_l.margins(x=0.18)
    S.grid(ax_l, axis="x")

    if inv.rolling_beta is not None and not inv.rolling_beta.empty:
        rb = inv.rolling_beta
        for i, col in enumerate(c for c in rb.columns if c not in ("n_obs", "intercept", "r2")):
            ax_r.plot(rb.index, rb[col], lw=1.4, color=S.PALETTE[i % len(S.PALETTE)], label=col)
        ax_r.set(ylabel="Unit footprint intensity (beta)", title="Rolling upwind source intensity")
    else:
        cdf = inv.contributions
        ax_r.plot(
            cdf.index, cdf["observed"], lw=0.9, color=S.OBSERVED, alpha=0.65, label="Observed"
        )
        ax_r.plot(cdf.index, cdf["predicted"], lw=1.2, color=S.MODELLED, label="Predicted")
        ax_r.plot(
            cdf.index, cdf["background"], lw=1.0, ls="--", color=S.NEUTRAL, label="Background"
        )
        ax_r.set(ylabel="Concentration", title="Footprint fit & background")
    S.format_time_axis(ax_r)
    S.grid(ax_r)
    S.legend(ax_r, loc="best")
    if title:
        fig.suptitle(title)
    return fig


@styled
def plot_shapley_interactions(
    result: Any,
    *,
    stat: str = "std",
    title: str | None = None,
    cmap: str | None = None,
    ax: Any | None = None,
) -> Any:
    """Visualise main effects (diagonal) and pairwise Shapley interactions (off-diagonal)."""
    if stat not in ("std", "mean"):
        raise ValueError(f"`stat` must be 'std' or 'mean', got {stat!r}.")
    mat = result.std_matrix if stat == "std" else result.mean_matrix
    arr, labels = mat.to_numpy(dtype=float), [str(c) for c in mat.columns]
    n, side, is_mean = len(labels), max(4.2, 0.72 * len(labels) + 1.8), stat == "mean"
    fig, ax = _ensure_fig_ax(ax, figsize=(side, max(3.8, side - 0.3)))
    vmax = max(float(np.nanmax(np.abs(arr))) if arr.size else 1.0, 1e-12)
    im = ax.imshow(
        arr,
        cmap=cmap or ("RdBu_r" if is_mean else "viridis"),
        vmin=-vmax if is_mean else 0.0,
        vmax=vmax,
        aspect="equal",
    )
    S.colorbar(fig, im, ax, label="Mean effect / interaction" if is_mean else "Temporal σ")
    ax.set_xticks(np.arange(n), labels, rotation=30, ha="right")
    ax.set_yticks(np.arange(n), labels)
    for i in range(n):
        for j in range(n):
            val = arr[i, j]
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=S.SMALL_SIZE,
                color="white" if ((abs(val) if is_mean else val) / vmax) > 0.6 else S.INK,
            )
    ax.set_title(title or f"Shapley interactions ({stat}; diag = main effect)")
    return fig


@styled
def plot_honest_did(res: Any, *, title: str | None = None, ax: Any | None = None) -> Any:
    """Visualise Rambachan & Roth (2023) sensitivity bounds across ``M``."""
    if hasattr(res, "table") and isinstance(res.table, pd.DataFrame):
        df, method, ci_level, breakdown_m = (
            res.table.copy(),
            str(getattr(res, "method", "relative_magnitude")),
            float(getattr(res, "ci_level", 0.95)),
            float(getattr(res, "breakdown_m", np.nan)),
        )
    elif isinstance(res, pd.DataFrame):
        df, method, ci_level, breakdown_m = res.copy(), "relative_magnitude", 0.95, float("nan")
    else:
        raise ValueError("Expected an HonestDiDResult or a DataFrame with M/id/ci columns.")
    required = {"M", "id_low", "id_high", "ci_low", "ci_high"}
    if not required <= set(df.columns):
        raise ValueError(
            f"Missing required HonestDiD columns: {sorted(required - set(df.columns))}"
        )

    df = df.sort_values("M").reset_index(drop=True)
    ms, ci_lo, ci_hi, id_lo, id_hi = (
        df[c].to_numpy(dtype=float) for c in ("M", "ci_low", "ci_high", "id_low", "id_high")
    )
    _, ax = _ensure_fig_ax(ax, figsize=(6.4, 3.4))
    cap = 0.018 * max(float(np.ptp(ms)) if ms.size > 1 else 1.0, 1e-6)
    ax.vlines(
        ms, ci_lo, ci_hi, color=S.MODELLED, lw=1.4, label=f"{int(round(ci_level * 100))}% robust CI"
    )
    ax.hlines(ci_lo, ms - cap, ms + cap, color=S.MODELLED, lw=1.2)
    ax.hlines(ci_hi, ms - cap, ms + cap, color=S.MODELLED, lw=1.2)
    ax.vlines(ms, id_lo, id_hi, color=S.INK, lw=4.0, alpha=0.85, label="Identified set")
    ax.scatter(
        ms, 0.5 * (id_lo + id_hi), s=18, color="white", edgecolor=S.INK, linewidth=0.9, zorder=4
    )
    S.zero_line(ax)
    if (
        np.isfinite(breakdown_m)
        and breakdown_m > 0.0
        and float(ms.min()) <= breakdown_m <= float(ms.max())
    ):
        ax.axvline(
            breakdown_m, ls=":", lw=1.1, color=S.NEUTRAL, label=f"Breakdown M* = {breakdown_m:.2g}"
        )
    ax.set(
        xlabel={
            "relative_magnitude": "M (relative magnitude)",
            "level_magnitude": "M (level magnitude)",
            "smoothness": "M (smoothness bound)",
        }.get(method, "M"),
        ylabel="ATT bound",
        title=title
        or (
            f"HonestDiD sensitivity ({method.replace('_', ' ')})"
            + (f" — M* = {breakdown_m:.2g}" if np.isfinite(breakdown_m) else "")
        ),
    )
    ax.margins(x=0.06)
    S.grid(ax)
    S.legend(ax)
    return ax


@styled
def plot_policy_placebo_audit(
    summary: Any,
    *,
    pre_observed: pd.Series | None = None,
    title: str | None = None,
    ylabel: str | None = None,
    unit: str | None = None,
    figsize: tuple[float, float] | None = None,
    axes: Sequence[Any] | None = None,
) -> Any:
    """Visualise a frozen policy baseline against pre-intervention placebo falsification.

    Produces a two-panel publication figure from a
    :class:`~normet.foundation.PolicyEffectSummary`:

    * **Left panel**: Observed post-intervention series vs frozen counterfactual baseline,
      horizon-stratified placebo prediction band (shown strictly within the calibrated
      placebo horizon), freeze cutoff line, and optional pre-freeze observed context.
    * **Right panel**: Individual pre-intervention placebo window effects alongside the
      post-intervention mean effect with Newey-West HAC, moving-block bootstrap, and
      finite-sample split-conformal intervals (annotating ``n/a`` explicitly whenever
      ``conformal_valid`` is ``False``).
    """
    required_attrs = (
        "horizon_bands",
        "placebo_audit",
        "freeze_at",
        "post_start",
        "mean_effect",
        "rel_effect_pct",
        "alpha",
        "mode",
        "hac_ci_low",
        "hac_ci_high",
        "bootstrap_ci_low",
        "bootstrap_ci_high",
        "conformal_valid",
        "conformal_ci_low",
        "conformal_ci_high",
        "placebo_band_halfwidth",
        "placebo_p_value",
    )
    missing = [a for a in required_attrs if not hasattr(summary, a)]
    if missing:
        raise TypeError(
            f"Expected a PolicyEffectSummary-like object; missing attribute(s): {missing}"
        )
    hb = summary.horizon_bands
    if not isinstance(hb, pd.DataFrame) or hb.empty:
        raise ValueError("summary.horizon_bands must be a non-empty DataFrame")
    pa = summary.placebo_audit
    if not hasattr(pa, "windows") or not isinstance(pa.windows, pd.DataFrame) or pa.windows.empty:
        raise ValueError("summary.placebo_audit.windows must be a non-empty DataFrame")

    import matplotlib.pyplot as plt

    if axes is not None:
        if len(axes) != 2:
            raise ValueError(f"axes must be a 2-tuple (ax_ts, ax_pl), got length {len(axes)}")
        ax_ts, ax_pl = axes
        fig = ax_ts.figure
    else:
        fig, (ax_ts, ax_pl) = plt.subplots(
            1,
            2,
            figsize=figsize or (10.4, 3.8),
            gridspec_kw={"width_ratios": [1.38, 1.0]},
            layout="constrained",
        )

    conf_pct = int(round((1.0 - float(summary.alpha)) * 100.0))
    unit_sfx = f" {unit}" if unit else ""

    # --- Left panel: trajectory, frozen baseline, and horizon-calibrated band ---
    idx = pd.DatetimeIndex(hb.index)
    freeze_ts = pd.Timestamp(summary.freeze_at)
    post_start_ts = pd.Timestamp(summary.post_start)
    if idx.tz is not None:
        if freeze_ts.tz is None:
            freeze_ts = freeze_ts.tz_localize(idx.tz)
        if post_start_ts.tz is None:
            post_start_ts = post_start_ts.tz_localize(idx.tz)
    else:
        if freeze_ts.tz is not None:
            freeze_ts = freeze_ts.tz_convert("UTC").tz_localize(None)
        if post_start_ts.tz is not None:
            post_start_ts = post_start_ts.tz_convert("UTC").tz_localize(None)

    if pre_observed is not None and len(pre_observed) > 0:
        pre_s = pre_observed.dropna()
        if isinstance(pre_s.index, pd.DatetimeIndex):
            pre_idx = pre_s.index
            f_cmp = (
                freeze_ts.tz_localize(pre_idx.tz)
                if (pre_idx.tz is not None and freeze_ts.tz is None)
                else (
                    freeze_ts.tz_convert("UTC").tz_localize(None)
                    if (pre_idx.tz is None and freeze_ts.tz is not None)
                    else freeze_ts
                )
            )
            pre_s = pre_s.loc[pre_idx < f_cmp]
        if len(pre_s) > 0:
            ax_ts.plot(
                pre_s.index,
                pre_s.to_numpy(dtype=float),
                color=S.NEUTRAL,
                lw=0.95,
                alpha=0.8,
                label="Pre-freeze observed",
            )

    pw_lo = pd.to_numeric(hb["pointwise_low"], errors="coerce").to_numpy(dtype=float)
    pw_hi = pd.to_numeric(hb["pointwise_high"], errors="coerce").to_numpy(dtype=float)
    band_ok = np.isfinite(pw_lo) & np.isfinite(pw_hi)
    if bool(band_ok.any()):
        ax_ts.fill_between(
            idx,
            pw_lo,
            pw_hi,
            where=band_ok,
            color=S.MODELLED,
            alpha=0.16,
            lw=0.0,
            label=f"{conf_pct}% placebo band",
        )
    ax_ts.plot(
        idx,
        pd.to_numeric(hb["observed"], errors="coerce").to_numpy(dtype=float),
        color=S.OBSERVED,
        lw=1.25,
        label="Observed",
    )
    ax_ts.plot(
        idx,
        pd.to_numeric(hb["baseline"], errors="coerce").to_numpy(dtype=float),
        color=S.MODELLED,
        lw=1.25,
        ls="--",
        label=f"Frozen baseline ({summary.mode})",
    )
    S.cutoff_line(ax_ts, freeze_ts)
    if post_start_ts > freeze_ts:
        ax_ts.axvline(post_start_ts, color=S.NEUTRAL, lw=0.85, ls=":", zorder=2)

    pct_str = (
        f"{float(summary.rel_effect_pct):+.1f}%"
        if np.isfinite(float(summary.rel_effect_pct))
        else "n/a"
    )
    eff_val = float(summary.mean_effect)
    _finish_ts(
        ax_ts,
        idx,
        title=f"Frozen baseline vs observed (effect = {eff_val:+.2f}{unit_sfx}, {pct_str})",
        ylabel=ylabel or (f"Concentration ({unit})" if unit else "Target"),
        loc="best",
    )

    # --- Right panel: placebo null distribution vs post-intervention intervals ---
    p_vals = (
        pd.to_numeric(pa.windows["mean_effect"], errors="coerce").dropna().to_numpy(dtype=float)
    )
    n_p = int(len(p_vals))
    bw = float(summary.placebo_band_halfwidth)
    if np.isfinite(bw) and bw > 0.0:
        ax_pl.axvspan(
            -bw,
            bw,
            color=S.NEUTRAL,
            alpha=0.15,
            lw=0.0,
            label=f"Placebo {conf_pct}% band (±{bw:.2f})",
        )
    ax_pl.axvline(0.0, color=S.INK, lw=0.85, ls=":", zorder=2)

    # Deterministic alternating vertical offsets so close placebo effects stay legible without a false slope
    order = np.argsort(p_vals)
    y_pts = np.full(n_p, 3.0, dtype=float)
    if n_p > 1:
        pattern = np.array([0.0, 0.11, -0.11, 0.055, -0.055], dtype=float)
        y_pts[order] = 3.0 + np.array([pattern[i % len(pattern)] for i in range(n_p)], dtype=float)
    ax_pl.scatter(
        p_vals,
        y_pts,
        s=24,
        facecolor="white",
        edgecolor=S.INK,
        linewidth=0.85,
        alpha=0.9,
        zorder=4,
        label=f"Placebos (n={n_p})",
    )

    def _draw_ci(y_row: float, lo: float, hi: float, color: str) -> None:
        if np.isfinite(lo) and np.isfinite(hi):
            ax_pl.hlines(y_row, lo, hi, color=color, lw=2.0, zorder=4)
            ax_pl.vlines([lo, hi], y_row - 0.12, y_row + 0.12, color=color, lw=1.2, zorder=4)
        ax_pl.scatter([eff_val], [y_row], s=32, color=color, edgecolor="white", lw=0.5, zorder=5)

    _draw_ci(2.0, float(summary.hac_ci_low), float(summary.hac_ci_high), S.OBSERVED)
    _draw_ci(1.0, float(summary.bootstrap_ci_low), float(summary.bootstrap_ci_high), S.SECONDARY)
    t_lo = float(getattr(summary, "placebo_t_ci_low", np.nan))
    t_hi = float(getattr(summary, "placebo_t_ci_high", np.nan))
    has_t = bool(np.isfinite(t_lo) and np.isfinite(t_hi))
    if has_t:
        _draw_ci(-1.0, t_lo, t_hi, S.MODELLED)
    if (
        bool(summary.conformal_valid)
        and np.isfinite(float(summary.conformal_ci_low))
        and np.isfinite(float(summary.conformal_ci_high))
    ):
        _draw_ci(0.0, float(summary.conformal_ci_low), float(summary.conformal_ci_high), S.MODELLED)
    else:
        min_p = int(getattr(pa, "min_placebos_for_conformal", 0))
        reason = str(getattr(summary, "conformal_invalid_reason", None) or "")
        if min_p > 0 and n_p < min_p:
            note = f"n/a (n={n_p} < {min_p})"
        elif reason:
            note = f"n/a ({reason.split(' (')[0].replace('_', ' ')})"
        else:
            note = "n/a"
        x_note = eff_val if np.isfinite(eff_val) else 0.0
        ax_pl.text(
            x_note,
            0.0,
            note,
            ha="center",
            va="center",
            fontsize=S.SMALL_SIZE,
            color=S.NEUTRAL,
            bbox={"facecolor": "white", "edgecolor": S.NEUTRAL, "alpha": 0.9, "pad": 1.8},
            zorder=5,
        )

    row_labels = [
        f"Split-conformal ({conf_pct}%)",
        f"Block bootstrap ({conf_pct}%)\nwithin window only",
        f"Newey-West HAC ({conf_pct}%)\nwithin window only",
        f"Placebos (n={n_p})",
    ]
    if has_t:
        row_labels.insert(0, f"Placebo t ({conf_pct}%)")
    ax_pl.set_yticks([float(i) for i in range(4 - len(row_labels), 4)])
    ax_pl.set_yticklabels(row_labels)
    ax_pl.set_ylim(-1.55 if has_t else -0.55, 3.55)
    ax_pl.set_xlabel(f"Mean effect: obs - baseline{f' ({unit})' if unit else ''}")
    non_ov = bool(getattr(pa, "metadata", {}).get("windows_non_overlapping", True))
    p_str = (
        f"{float(summary.placebo_p_value):.3f}"
        if np.isfinite(float(summary.placebo_p_value))
        else "n/a"
    )
    ov_tag = "" if non_ov else " [overlapping]"
    ax_pl.set_title(f"Pre-intervention placebo test (p = {p_str}{ov_tag})")
    ax_pl.margins(x=0.10)
    S.grid(ax_pl, axis="x")
    S.legend(ax_pl, loc="best")

    if title:
        fig.suptitle(title)
    return fig
