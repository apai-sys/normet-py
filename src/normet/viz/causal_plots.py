"""Synthetic control bands and event studies."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from . import style as S
from .style import styled


def _ensure_ax(ax: Any) -> Any:
    if ax is None:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    return ax


def _finish_effect_ax(
    ax: Any,
    title: str,
    *,
    time_axis: bool = False,
    xlabel: str | None = None,
    margin_x: float = 0.0,
) -> Any:
    ax.set_title(title)
    if time_axis:
        S.format_time_axis(ax)
    elif xlabel is not None:
        ax.set_xlabel(xlabel)
    ax.set_ylabel("Effect (observed − synthetic)")
    ax.margins(x=margin_x)
    S.legend(ax)
    S.grid(ax)
    return ax


@styled
def plot_effect_with_bands(
    bands_df: pd.DataFrame | Mapping[str, Any],
    cutoff_date: object | None = None,
    title: str = "Effect with Placebo Bands",
    ax: Any = None,
) -> Any:
    """Plot treated effect with placebo-based uncertainty bands (date or event-time index)."""
    if isinstance(bands_df, Mapping):
        if "bands" not in bands_df or not isinstance(bands_df["bands"], pd.DataFrame):
            raise ValueError(
                "Mapping passed to plot_effect_with_bands must contain a 'bands' DataFrame."
            )
        bands_df = bands_df["bands"]
    ax = _ensure_ax(ax)
    if "effect" not in bands_df.columns:
        raise ValueError("bands_df must have an 'effect' column.")
    lower_col = (
        "lower" if "lower" in bands_df.columns else ("low" if "low" in bands_df.columns else None)
    )
    upper_col = (
        "upper" if "upper" in bands_df.columns else ("high" if "high" in bands_df.columns else None)
    )
    idx, is_dt = bands_df.index, pd.api.types.is_datetime64_any_dtype(bands_df.index)
    if lower_col and upper_col:
        ax.fill_between(
            idx,
            bands_df[lower_col],
            bands_df[upper_col],
            color=S.NEUTRAL,
            alpha=0.3,
            lw=0,
            label="placebo band",
        )
    ax.plot(idx, bands_df["effect"], lw=1.2, color=S.MODELLED, label="treated effect")
    S.zero_line(ax)
    if cutoff_date is not None:
        try:
            S.cutoff_line(ax, pd.to_datetime(cutoff_date) if is_dt else int(cutoff_date))  # type: ignore[call-overload]
        except Exception:
            pass
    return _finish_effect_ax(ax, title, time_axis=is_dt, xlabel=None if is_dt else "Event time")


@styled
def plot_uncertainty_bands(
    out: dict,
    cutoff_date: object | None = None,
    title: str = "SCM Effect with Uncertainty Bands",
    ax: Any = None,
) -> Any:
    """Plot synthetic-control treatment effects with bootstrap or jackknife uncertainty bands."""
    if out is None or "treated" not in out:
        raise ValueError("`out` must include key 'treated'.")
    df_true = out["treated"]
    if not isinstance(df_true, pd.DataFrame) or "effect" not in df_true.columns:
        raise ValueError("`out['treated']` must be a DataFrame with an 'effect' column.")
    ax, low, high = _ensure_ax(ax), out.get("low"), out.get("high")
    if low is not None and high is not None:
        lbl = (
            "jackknife band"
            if "jackknife_effects" in out
            else ("bootstrap band" if "bootstrap" in title.lower() else "uncertainty band")
        )
        ax.fill_between(
            df_true.index,
            low.reindex(df_true.index),
            high.reindex(df_true.index),
            color=S.MODELLED,
            alpha=0.18,
            lw=0,
            label=lbl,
        )
    ax.plot(df_true.index, df_true["effect"], lw=1.2, color=S.MODELLED, label="treated effect")
    S.zero_line(ax)
    if cutoff_date is not None:
        S.cutoff_line(ax, pd.to_datetime(cutoff_date))  # type: ignore[call-overload]
    return _finish_effect_ax(ax, title, time_axis=isinstance(df_true.index, pd.DatetimeIndex))


@styled
def plot_event_study(
    eff_by_period: pd.DataFrame | dict,
    cutoff_date: object,
    *,
    band: pd.DataFrame | None = None,
    title: str = "Event study",
    ax: Any = None,
) -> Any:
    """Plot treated effect against period-indexed event time with pre/post colouring and optional post band."""
    df = eff_by_period.get("treated") if isinstance(eff_by_period, dict) else eff_by_period
    if not isinstance(df, pd.DataFrame) or "effect" not in df.columns:
        raise ValueError("`eff_by_period` must be a DataFrame with an 'effect' column.")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("`eff_by_period` must be indexed by dates.")

    df = df.sort_index()
    cut: Any = cutoff_date
    post: np.ndarray = np.asarray(df.index >= pd.Timestamp(cut), dtype=np.bool_)
    n_pre, n_post = int((~post).sum()), int(post.sum())
    event_time, effect, ax = (
        np.arange(-n_pre, n_post),
        df["effect"].to_numpy(dtype=float),
        _ensure_ax(ax),
    )

    if band is not None and n_post:
        cols = next(
            (
                (lo, hi)
                for lo, hi in (
                    ("ci_lo", "ci_hi"),
                    ("lower", "upper"),
                    ("low", "high"),
                    ("p10", "p90"),
                )
                if lo in band.columns and hi in band.columns
            ),
            None,
        )
        if cols is None:
            raise ValueError(
                "`band` must have ci_lo/ci_hi, lower/upper, low/high or p10/p90 columns."
            )
        lo_col, hi_col = cols
        band = (
            band.reindex(df.index[post]) if isinstance(band.index, pd.DatetimeIndex) else band
        ).reset_index(drop=True)
        if len(band) == 0 or band[lo_col].isna().all():
            raise ValueError("`band` does not cover the post-period.")
        n_draw = min(n_post, len(band))
        ax.fill_between(
            event_time[post][:n_draw],
            band[lo_col].to_numpy(dtype=float)[:n_draw],
            band[hi_col].to_numpy(dtype=float)[:n_draw],
            color=S.MODELLED,
            alpha=0.18,
            lw=0,
            label="placebo band",
        )

    if n_pre:
        ax.plot(
            event_time[:n_pre],
            effect[:n_pre],
            lw=1.0,
            color=S.NEUTRAL,
            marker="o",
            ms=3,
            label="pre-period",
        )
    if n_post:
        ax.plot(
            event_time[post],
            effect[post],
            lw=1.0,
            color=S.MODELLED,
            marker="o",
            ms=3,
            label="post-period",
        )
    S.zero_line(ax)
    S.cutoff_line(ax, 0)
    return _finish_effect_ax(ax, title, xlabel="Periods since cutoff", margin_x=0.02)
