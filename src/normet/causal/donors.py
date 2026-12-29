"""Rank and screen synthetic-control donors on pre-cutoff data."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..core.engine import engine_operation, resolve_engine
from ..core.time_align import _align_timestamp
from ._common import solve_simplex_weights

__all__ = ["select_donors"]

#: Fewest complete pre-cutoff rows a unit needs before its weather response is fitted.
_MIN_DEWEATHER_ROWS = 30


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < 3 or min(float(np.std(a[ok])), float(np.std(b[ok]))) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def select_donors(
    df: pd.DataFrame,
    *,
    method: str = "correlation",
    date_col: str = "date",
    unit_col: str = "ID",
    outcome_col: str = "value",
    treated_unit: str,
    cutoff_date: str | pd.Timestamp,
    donors: Sequence[str] | None = None,
    met_cols: Sequence[str] | None = None,
    top_k: int | None = None,
    min_similarity: float | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Rank candidate donors by how closely they follow the treated unit before the cutoff.

    Parameters
    ----------
    method
        * ``"correlation"`` (default): Pearson correlation of the pre-cutoff series,
          with simplex matching weights over the selected donors. With ``met_cols``
          each unit's own weather response is removed first. Without them, a site
          that merely shares the treated unit's weather can outrank one that shares
          its emissions.
        * ``"chronos"``: similarity of Chronos embeddings, through
          :func:`normet.foundation.select_donors_by_embedding`.
    met_cols
        Weather columns to remove before correlating (``"correlation"`` only).
    top_k, min_similarity
        Keep at most ``top_k`` donors, and only those at least this similar.
    **kwargs
        ``l2_penalty`` (default 0.05) for ``"correlation"``; the options of
        ``select_donors_by_embedding`` for ``"chronos"``.

    Returns
    -------
    pandas.DataFrame
        One row per candidate, most similar first: ``unit``, ``similarity``,
        ``raw_similarity`` (without weather removal), ``rank``, ``selected`` and
        ``weight``. A unit with too little usable data has a NaN similarity, is
        ranked last and is never selected.
    """
    mode = (method or "correlation").strip().lower()
    if mode not in {"correlation", "chronos"}:
        raise ValueError(f"method must be 'correlation' or 'chronos', got {method!r}.")
    met = [str(c) for c in dict.fromkeys(met_cols or ())]
    if mode == "chronos":
        if met:
            raise ValueError("met_cols applies to method='correlation' only.")
        select_donors_by_embedding = engine_operation(resolve_engine(mode), "select_donors")

        return select_donors_by_embedding(
            df,
            date_col=date_col,
            unit_col=unit_col,
            outcome_col=outcome_col,
            treated_unit=treated_unit,
            cutoff_date=cutoff_date,
            donors=donors,
            top_k=top_k,
            min_similarity=min_similarity,
            **kwargs,
        )

    if top_k is not None and int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    l2_penalty = float(kwargs.pop("l2_penalty", 0.05))
    if kwargs:
        raise TypeError(f"Unexpected keyword arguments for method='correlation': {sorted(kwargs)}")
    if absent := [c for c in (date_col, unit_col, outcome_col, *met) if c not in df.columns]:
        raise KeyError(f"Column(s) not found in df: {absent}")

    work = df.loc[df[unit_col].notna()].copy()
    work[date_col] = pd.to_datetime(work[date_col])
    work[unit_col] = work[unit_col].astype(str)
    pre = work.loc[work[date_col] < _align_timestamp(cutoff_date, work[date_col])]
    if pre.empty:
        raise ValueError("No pre-cutoff observations available before `cutoff_date`.")
    raw = pre.pivot_table(
        index=date_col, columns=unit_col, values=outcome_col, aggfunc="mean"
    ).sort_index()
    treated = str(treated_unit)
    if treated not in raw.columns:
        raise ValueError(f"Treated unit {treated_unit!r} absent in pre-cutoff period.")
    wanted = list(raw.columns) if donors is None else [str(d) for d in dict.fromkeys(donors)]
    pool = [d for d in wanted if d in raw.columns and d != treated]
    if not pool:
        raise ValueError("No valid candidate donors available in pre-cutoff period.")

    panel = raw
    if met:
        remove_weather = engine_operation(resolve_engine("world_model"), "remove_weather")
        panel = pd.DataFrame(
            {
                u: remove_weather(pre, u, date_col, unit_col, outcome_col, met, _MIN_DEWEATHER_ROWS)
                for u in [treated, *pool]
            }
        ).sort_index()
        if panel[treated].isna().all():
            raise ValueError(
                f"Treated unit {treated_unit!r} has fewer than {_MIN_DEWEATHER_ROWS} pre-cutoff "
                "rows with the outcome and every met_cols column present."
            )

    yt, yt_raw = panel[treated].to_numpy(dtype=float), raw[treated].to_numpy(dtype=float)
    table = pd.DataFrame(
        {
            "unit": pool,
            "similarity": [_correlation(yt, panel[d].to_numpy(dtype=float)) for d in pool],
            "raw_similarity": [_correlation(yt_raw, raw[d].to_numpy(dtype=float)) for d in pool],
        }
    ).sort_values(["similarity", "unit"], ascending=[False, True], ignore_index=True)
    table["rank"] = np.arange(1, len(table) + 1)
    chosen = table["similarity"].notna()
    if min_similarity is not None:
        chosen &= table["similarity"] >= float(min_similarity)
    if top_k is not None:
        chosen &= table["rank"] <= int(top_k)
    table["selected"] = chosen
    table["weight"] = 0.0
    picked = table.loc[chosen, "unit"].tolist()
    if picked:
        x = panel[picked].to_numpy(dtype=float)
        ok = np.isfinite(yt) & np.isfinite(x).all(axis=1)
        if int(ok.sum()) >= 3:
            table.loc[chosen, "weight"] = solve_simplex_weights(
                x[ok] - x[ok].mean(axis=0), yt[ok] - yt[ok].mean(), l2_penalty=l2_penalty
            )
    return table
