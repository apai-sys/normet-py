"""Multi-scale meteorological-influence decomposition across fast/meso/slow rolling windows."""

from __future__ import annotations

import pandas as pd

from ..utils import progress
from ..utils._config import DEFAULT_SEED
from ..utils.logging import get_logger

log = get_logger(__name__)
__all__ = ["rolling_mean_series", "compute_multiscale"]
MIN_WINDOWS = 2


def rolling_mean_series(
    *,
    df_prep: pd.DataFrame,
    model: object,
    covariates: list[str],
    variables_resample: list[str] | None,
    window_days: int,
    n_samples: int,
    n_cores: int | None,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.Series | None, int, str | None]:
    """Row-wise mean across overlapping rolling windows of width *window_days*."""
    from normet import rolling, window_columns

    span_days = (df_prep["date"].max() - df_prep["date"].min()).total_seconds() / 86400.0 + 1
    if span_days < window_days:
        return (
            None,
            0,
            f"the record spans {span_days:.0f} d, shorter than the {window_days} d window",
        )
    res = rolling(
        df=df_prep,
        model=model,
        covariates=covariates,
        variables_resample=variables_resample,
        window_days=window_days,
        rolling_every=max(1, window_days // 4),
        n_samples=n_samples,
        n_cores=n_cores,
        seed=seed,
    )
    if len(cols := window_columns(res)) < MIN_WINDOWS:
        return (
            None,
            len(cols),
            f"only {len(cols)} window(s) fit in the record — need at least {MIN_WINDOWS} for a meaningful {window_days} d scale (a single window degenerates to the full-record baseline)",
        )
    return res[cols].mean(axis=1, skipna=True), len(cols), None


def compute_multiscale(
    *,
    df_prep: pd.DataFrame,
    model: object,
    covariates: list[str],
    variables_resample: list[str] | None,
    y_inf: pd.Series | None = None,
    fast_days: int = 14,
    meso_days: int = 90,
    slow_days: int = 365,
    n_samples: int = 100,
    n_cores: int | None = None,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Compute fast/meso/slow scale-space series and their adjacent detail bands.

    ``y_inf`` is the same model's normalisation over the whole record, with the same
    variables averaged out; it is computed here when not given.
    """
    scales, notes = {}, []
    if y_inf is None:
        from normet import normalise

        y_inf = normalise(
            df_prep,
            model,
            covariates=covariates,
            variables_resample=variables_resample,
            n_samples=n_samples,
            n_cores=n_cores,
            seed=seed,
        )["normalised"]
        notes.append(
            "Y_∞ was computed for this decomposition: the normalisation on its tab used another engine or other resampled variables."
        )
    for idx, (key, days) in enumerate(
        (("fast", fast_days), ("meso", meso_days), ("slow", slow_days))
    ):
        with progress.part(idx, 3):
            series, n_win, reason = rolling_mean_series(
                df_prep=df_prep,
                model=model,
                covariates=covariates,
                variables_resample=variables_resample,
                window_days=days,
                n_samples=n_samples,
                n_cores=n_cores,
                seed=seed + idx,
            )
        scales[key] = series
        if reason:
            notes.append(f"{days} d scale skipped: {reason}")
        log.info(
            "Multi-scale: Y_%s (%d d) -> %s",
            key,
            days,
            f"{n_win} windows" if series is not None else f"skipped ({reason})",
        )

    def _diff(a: pd.Series | None, b: pd.Series | None) -> pd.Series | None:
        if a is None or b is None:
            return None
        d = (a.reindex(idx := a.index.intersection(b.index)) - b.reindex(idx)).dropna()
        return d if len(d) else None

    return {
        "fast_days": fast_days,
        "meso_days": meso_days,
        "slow_days": slow_days,
        "Y_fast": scales["fast"],
        "Y_meso": scales["meso"],
        "Y_slow": scales["slow"],
        "Y_inf": y_inf,
        "notes": notes,
        "D_fast": _diff(scales["fast"], scales["meso"]),
        "D_meso": _diff(scales["meso"], scales["slow"]),
        "D_slow": _diff(scales["slow"], y_inf),
    }
