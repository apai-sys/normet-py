# src/normet/causal/panel.py
"""Build a clean, dense long-format panel for synthetic-control estimators."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.exceptions import DataError
from ..utils._time import to_datetime_coerced
from ..utils.logging import get_logger

log = get_logger(__name__)

__all__ = ["prepare_panel"]


def _mask_long_gaps(na: np.ndarray, max_gap: int) -> np.ndarray:
    """Return a boolean mask of NaN positions inside runs longer than ``max_gap``."""
    out = np.zeros_like(na, dtype=bool)
    n, i = na.size, 0
    while i < n:
        if not na[i]:
            i += 1
            continue
        j = i
        while j < n and na[j]:
            j += 1
        if (j - i) > max_gap:
            out[i:j] = True
        i = j
    return out


def _interpolate_segment(seg: pd.DataFrame, max_gap: int | None) -> pd.DataFrame:
    """Linearly interpolate a pre- or post-cutoff block, respecting ``max_gap``."""
    if max_gap == 0:
        return seg.copy()
    filled = seg.interpolate(method="linear", limit_direction="both")
    if max_gap is None:
        return filled
    for col in seg.columns:
        too_long = _mask_long_gaps(seg[col].isna().to_numpy(dtype=bool), max_gap)
        if too_long.any():
            vals = filled[col].to_numpy(dtype=float, copy=True)
            vals[too_long] = np.nan
            filled[col] = vals
    return filled


def prepare_panel(
    df: pd.DataFrame,
    *,
    date_col: str,
    unit_col: str,
    outcome_col: str,
    cutoff_date: str,
    treated_unit: str | None = None,
    min_coverage: float = 0.65,
    date_from: str | None = None,
    date_to: str | None = None,
    freq: str = "D",
    max_donor_ratio: float = 0.3,
    max_gap: int | None = None,
    split_interpolation: bool = True,
) -> pd.DataFrame:
    """Screen, densify, and interpolate a ragged long panel for SCM, attaching diagnostics to ``attrs``."""
    if max_gap is not None and int(max_gap) < 0:
        raise ValueError(f"max_gap must be non-negative or None, got {max_gap}")
    max_gap_eff = int(max_gap) if max_gap is not None else None

    d = df[[date_col, unit_col, outcome_col]].copy()
    d[date_col] = to_datetime_coerced(d[date_col])
    if d[date_col].isna().any():
        raise DataError(f"Some rows have invalid `{date_col}` values after coercion.")
    if d[date_col].dt.tz is not None:
        d[date_col] = d[date_col].dt.tz_convert("UTC").dt.tz_localize(None)

    wide = (
        d.pivot_table(index=date_col, columns=unit_col, values=outcome_col, aggfunc="mean")
        .resample(freq)
        .mean()
    )
    full_range = pd.date_range(
        pd.to_datetime(date_from) if date_from else wide.index.min(),
        pd.to_datetime(date_to) if date_to else wide.index.max(),
        freq=freq,
    )
    wide = wide.reindex(full_range)
    wide.index.name = date_col

    cutoff_ts = pd.to_datetime(cutoff_date)
    pre_mask, post_mask = full_range < cutoff_ts, full_range >= cutoff_ts
    if not pre_mask.any() or not post_mask.any():
        raise DataError(
            f"`cutoff_date`={cutoff_date} leaves an empty pre- or post-period "
            f"within [{full_range.min().date()}, {full_range.max().date()}]."
        )

    pre_cov, post_cov = wide[pre_mask].notna().mean(), wide[post_mask].notna().mean()
    coverage = pd.DataFrame({"pre_coverage": pre_cov, "post_coverage": post_cov})
    keep = (pre_cov >= min_coverage) & (post_cov >= min_coverage)
    if treated_unit is not None:
        if treated_unit not in wide.columns:
            raise DataError(f"`treated_unit`='{treated_unit}' not found in `{unit_col}`.")
        keep[treated_unit] = True

    n_dropped = int((~keep).sum())
    if n_dropped:
        log.info(
            "prepare_panel: dropping %d/%d units below min_coverage=%.0f%%.",
            n_dropped,
            len(keep),
            min_coverage * 100,
        )
    wide = wide.loc[:, keep[keep].index]

    if split_interpolation:
        wide = pd.concat(
            [
                _interpolate_segment(wide.loc[pre_mask], max_gap_eff),
                _interpolate_segment(wide.loc[post_mask], max_gap_eff),
            ],
            axis=0,
        ).reindex(wide.index)
    else:
        wide = _interpolate_segment(wide, max_gap_eff)

    still_missing = wide.columns[wide.isna().any()]
    if treated_unit is not None and treated_unit in still_missing:
        raise DataError(
            f"`treated_unit`='{treated_unit}' still has missing values after interpolation; "
            "it has no usable data across the requested date range."
        )
    if len(still_missing):
        log.warning(
            "prepare_panel: dropping %d unit(s) still incomplete after interpolation: %s",
            len(still_missing),
            list(still_missing),
        )
        wide = wide.drop(columns=still_missing)

    n_pre = int(pre_mask.sum())
    n_donors = wide.shape[1] - (
        1 if treated_unit is not None and treated_unit in wide.columns else 0
    )
    donor_ratio = n_donors / n_pre if n_pre else float("inf")
    if donor_ratio > max_donor_ratio:
        log.warning(
            "prepare_panel: %d donors vs %d pre-period rows (ratio=%.2f > max_donor_ratio=%.2f).",
            n_donors,
            n_pre,
            donor_ratio,
            max_donor_ratio,
        )

    long_panel = wide.reset_index().melt(
        id_vars=date_col, var_name=unit_col, value_name=outcome_col
    )
    long_panel.attrs.update(
        coverage=coverage,
        n_donors=n_donors,
        n_pre_period_rows=n_pre,
        donor_ratio=donor_ratio,
        split_interpolation=bool(split_interpolation),
        max_gap=max_gap_eff,
    )
    log.info(
        "prepare_panel: %d units (%d donors%s), %d rows/unit, donor_ratio=%.2f.",
        wide.shape[1],
        n_donors,
        f" + treated '{treated_unit}'" if treated_unit else "",
        wide.shape[0],
        donor_ratio,
    )
    return long_panel
