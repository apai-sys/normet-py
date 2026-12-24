"""Trend analysis helpers for the Trend tab: series extraction, seasonal detection, verdicts, figures."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _datetime_index(frame: pd.DataFrame) -> pd.DatetimeIndex | None:
    return (
        frame.index
        if isinstance(frame.index, pd.DatetimeIndex)
        else (pd.to_datetime(frame["date"], errors="coerce") if "date" in frame.columns else None)
    )


def trend_series(frame: pd.DataFrame, column: str) -> pd.Series:
    """Return *column* from *frame* indexed by datetime when available."""
    if column not in frame.columns:
        raise ValueError(f"the table has no {column!r} column")
    s = frame[column].copy()
    if (idx := _datetime_index(frame)) is not None:
        s.index = idx
    s.name = column
    return s


def auto_seasonal(index: pd.DatetimeIndex, n: int) -> tuple[int | None, str]:
    """The cycle *index*'s step implies (:func:`normet.infer_seasonal_period`), and a note (none now)."""
    from normet.analysis.trend import infer_seasonal_period

    return infer_seasonal_period(index, n), ""


MONTH_COVER = 0.5  # of a month's steps; a mean of fewer stands for those days, not the month


def prepared_series(
    frame: pd.DataFrame, column: str, aggregate: str = "none"
) -> tuple[pd.Series, str]:
    """The series a trend is tested on, and a note where monthly means were left out.

    Months stay on a complete grid -- one without a mean is missing, not dropped -- so
    every value keeps its own month of the year.
    """
    series = long_term_series(frame) if column == "long-term" else trend_series(frame, column)
    if aggregate != "monthly":
        return series, ""
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("monthly aggregation needs a datetime index (or a 'date' column)")
    series = series[series.index.notna()].sort_index()
    step = pd.Series(series.index.unique()).diff().median()
    grouped = series.resample("ME")
    monthly, counts = grouped.mean(), grouped.count()
    if pd.isna(step) or step >= pd.Timedelta(days=28):
        return monthly, ""
    expected = monthly.index.days_in_month * (pd.Timedelta(days=1) / step)
    thin = (counts > 0) & (counts.to_numpy() < MONTH_COVER * expected)
    note = (
        f"{int(thin.sum())} month(s) with fewer than half of their values were left out of the monthly means."
        if thin.any()
        else ""
    )
    return monthly.mask(thin), note


def trend_call(
    frame: pd.DataFrame,
    column: str,
    *,
    series_name: str | None = None,
    seasonal_period: int | None = None,
    n_bootstrap: int = 1000,
    seed: int = 7_654_321,
    aggregate: str = "none",
    block_length: int | None = None,
    bootstrap_scheme: str = "moving",
    replicate_estimator: str = "ols",
) -> Any:
    """Run :func:`normet.trend` on a column (or ``"long-term"``) of *frame*."""
    from normet import trend

    series, _ = prepared_series(frame, column, aggregate)
    return trend(
        series,
        name=series_name or (None if series.name is None else str(series.name)),
        seasonal_period=seasonal_period,
        block_length=block_length,
        n_bootstrap=n_bootstrap,
        seed=seed,
        bootstrap_scheme=bootstrap_scheme,
        replicate_estimator=replicate_estimator,
    )


def long_term_series(frame: pd.DataFrame) -> pd.Series:
    """Return separated long-term level ``date_unix + emi_base`` from an emission decomposition."""
    for col in ("date_unix", "emi_base"):
        if col not in frame.columns:
            raise ValueError(f"the table has no {col!r} column")
    s = (frame["date_unix"] + frame["emi_base"]).copy()
    if (idx := _datetime_index(frame)) is not None:
        s.index = idx
    s.name = "long-term trend (separated)"
    return s


def trend_breaks_call(
    frame: pd.DataFrame,
    column: str,
    *,
    series_name: str | None = None,
    seasonal_period: int | None = None,
    max_segments: int = 2,
    n_bootstrap: int = 500,
    seed: int = 7_654_321,
    alpha: float = 0.05,
    aggregate: str = "none",
) -> Any:
    """Run :func:`normet.detect_trend_breaks` on a column (or ``"long-term"``) of *frame*.

    *seasonal_period* removes that cycle (slot means, fitted with one line) before the
    search: a cycle left in hides breaks.
    """
    from normet import detect_trend_breaks

    series, _ = prepared_series(frame, column, aggregate)
    return detect_trend_breaks(
        series,
        name=series_name or (None if series.name is None else str(series.name)),
        seasonal_period=seasonal_period,
        max_segments=int(max_segments),
        n_bootstrap=int(n_bootstrap),
        seed=seed,
        alpha=alpha,
    )


def _quoted(res: Any) -> float:
    return res.p_wald_boot if res.p_wald_boot is not None else res.test.p


def _fmt_p(p: Any) -> str:
    """Format a p-value in trend verdicts without printing exact '0'."""
    v = float(p)
    if v != v:
        return "nan"
    if v == 0.0:
        return "< 0.001"
    return f"{v:.3g}"


def trend_verdict(res: Any, name: str = "series") -> tuple[str, str]:
    """Return ``(level, message)`` verdict for a single-slope trend result."""
    slope, quoted, per = (
        res.slope,
        _quoted(res),
        ("per day" if res.slope.time_unit == "day" else "per step"),
    )
    if res.ar_autocorrelated and res.p_wald_boot is None:
        return (
            "warn",
            f"{name}: AR(1) residual autocorrelation (acf {res.ar1_acf:.2f}) was found but the block bootstrap gave no usable interval -- the slope stands without an honest error bar; do not quote a trend from the record yet.",
        )
    ci = f", 95% CI [{slope.ci_low:.4g}, {slope.ci_high:.4g}]"
    if res.ar_autocorrelated and res.test.p < 0.05 and quoted >= 0.05:
        return (
            "warn",
            f"{name}: the classical Mann-Kendall test is significant (p {_fmt_p(res.test.p)}) but the record is autocorrelated (AR(1) acf {res.ar1_acf:.2f}) and the block-bootstrap correction does not confirm it (p {_fmt_p(quoted)}). Do not quote a trend from the record yet.",
        )
    if res.ar_autocorrelated and quoted < 0.05:
        also = (
            " and the block-bootstrap-corrected test"
            if res.test.p < 0.05
            else f" that the classical test missed (MK p {_fmt_p(res.test.p)}); the block bootstrap found it"
        )
        return (
            "ok",
            f"{name}: significant {res.test.direction} trend{also}, slope {slope.slope:.4g} {per}{ci}; the corrected p is {_fmt_p(quoted)}, the one to quote.",
        )
    if quoted < 0.05:
        extra = (
            f", MK p {_fmt_p(res.test.p)}"
            if res.ar_autocorrelated
            else f" (MK p {_fmt_p(res.test.p)})"
        )
        return (
            "ok",
            f"{name}: significant {res.test.direction} trend, slope {slope.slope:.4g} {per}{ci}, p {_fmt_p(quoted)}{extra}.",
        )
    return (
        "warn",
        f"{name}: no significant trend at the 5% level (p {_fmt_p(quoted)}); slope {slope.slope:.4g} {per}{ci}.",
    )


def _break_index_value(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value)
    return np.atleast_1d(value).item() if hasattr(value, "item") else value


def _fmt_break(value: Any) -> str:
    try:
        from normet.analysis.trend import _fmt_index as _fmt

        return _fmt(value)
    except Exception:  # noqa: BLE001
        return str(value)


def trend_breaks_verdict(res: Any, name: str = "series") -> tuple[str, str]:
    """Return ``(level, message)`` verdict for a segmented trend result."""
    if res.n_segments > 1:
        breaks = ", ".join(f"{v} ({_fmt_break(v)})" for v in res.starts[1:])
        return (
            "ok",
            f"{name}: the trend breaks -- {res.n_segments} segments, at {breaks}. The block bootstrap gives p={res.p_value:.3g} < {res.alpha} over {res.n_bootstrap} resamples (block length {res.block_length}), the p to quote; the split cuts the single-slope SSE by {res.improvement_pct:.1f}%. The segment table gives each Theil-Sen slope and its interval; compare adjacent segments on those.",
        )
    p = res.p_value if res.p_value is not None else float("nan")
    return (
        "warn",
        f"{name}: no break the gates accept for {res.max_segments} segments -- one regime reported. The search's best cut sits at {_fmt_break(res.best_break)} and would cut the single-slope SSE by {res.best_split_pct:.1f}%, but the same search on {res.n_bootstrap} block-bootstrapped resamples reaches at least that with p={p:.3g} >= {res.alpha}, so it is noise, not a regime change; the record trends as one slope (the table's).",
    )


def _time_days(index: Any) -> np.ndarray:
    return np.asarray(
        (index - index[0]).total_seconds() / 86400.0
        if isinstance(index, pd.DatetimeIndex)
        else index.to_numpy(dtype=float),
        dtype=float,
    )


def _segment_lines(series: pd.Series, res: Any) -> list[tuple[Any, np.ndarray, float]]:
    out, data = [], series.dropna()
    if data.size < 2:
        return out
    time = pd.Series(_time_days(data.index), index=data.index)
    for start, end, seg in zip(res.starts, res.ends, res.segments, strict=True):
        try:
            part = data[(data.index >= start) & (data.index <= end)]
        except TypeError:
            continue
        if len(part) >= 2:
            d = time.loc[part.index].to_numpy(dtype=float)
            out.append(
                (
                    part.index,
                    float(part.to_numpy(dtype=float).mean()) + float(seg.slope) * (d - d.mean()),
                    float(seg.slope),
                )
            )
    return out


def _finish_trend_fig(fig: Any, ax: Any, series: pd.Series, *, legend: bool = True) -> Any:
    from normet.viz import style as S

    from .figure_interact import _figure_note

    if legend:
        S.legend(ax, loc="upper right", ncols=2)
    ax.margins(x=0)
    S.grid(ax)
    S.format_time_axis(ax)
    fig.tight_layout()
    _figure_note(fig, {"series": [(ax, series.index, [("series", series.to_numpy())])]})
    return fig


def trend_breaks_fig(series: pd.Series, res: Any) -> Any:
    """Plot *series* with piecewise Theil-Sen segment lines and break markers."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    from normet.viz import style as S

    with mpl.rc_context(S.rc()):
        fig, ax = plt.subplots(figsize=(8, 3))
        S.line(
            ax,
            series.index,
            series.to_numpy(),
            lw=0.6,
            color=S.OBSERVED,
            alpha=0.55,
            label="series",
        )
        lines, per = (
            _segment_lines(series, res),
            ("per day" if res.time_unit == "day" else "per step"),
        )
        labels = (
            [f"segment {i} ({s.slope:+.4g} {per})" for i, s in enumerate(res.segments, 1)]
            if res.n_segments > 1
            else [f"Theil-Sen slope ({res.segments[0].slope:.4g} {per})"]
        )
        for (idx, y, _), name in zip(lines, labels, strict=False):
            S.line(ax, idx, y, lw=1.4, color=S.MODELLED, label=name)
        if res.n_segments > 1:
            mid_level = float(np.nanmean(series.to_numpy()))
            for start in res.starts[1:]:
                at = _break_index_value(start)
                ax.axvline(at, color=S.REFERENCE, ls="--", lw=0.7)
                ax.annotate(
                    f"break\n{_fmt_break(start)}",
                    xy=(at, mid_level),
                    xytext=(4, 0),
                    textcoords="offset points",
                    fontsize=S.SMALL_SIZE + 0.5,
                )
        return _finish_trend_fig(fig, ax, series, legend=bool(lines))


def trend_fig(series: pd.Series, res: Any) -> Any:
    """Plot *series* with its Theil-Sen robust trend line."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    from normet.viz import style as S

    with mpl.rc_context(S.rc()):
        fig, ax = plt.subplots(figsize=(8, 3))
        S.line(
            ax,
            series.index,
            series.to_numpy(),
            lw=0.6,
            color=S.OBSERVED,
            alpha=0.55,
            label="series",
        )
        if series.dropna().size >= 2:
            d, slope = _time_days(series.index), float(res.slope.slope)
            per = "per day" if res.slope.time_unit == "day" else "per step"
            S.line(
                ax,
                series.index,
                float(series.mean()) + slope * (d - d.mean()),
                lw=1.4,
                color=S.MODELLED,
                label=f"Theil–Sen slope ({slope:.4g} {per})",
            )
        return _finish_trend_fig(fig, ax, series)
