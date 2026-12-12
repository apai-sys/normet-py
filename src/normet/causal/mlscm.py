# src/normet/causal/mlscm.py
"""ML-augmented synthetic control (**experimental**, see :func:`mlscm`)."""

from __future__ import annotations

import re
import warnings
from typing import Any

import pandas as pd

from ..core.exceptions import ExperimentalWarning
from ..model.predict import ml_predict
from ..model.train import build_model
from ..utils.logging import get_logger
from ._common import _build_synthetic_df

log = get_logger(__name__)

__all__ = ["mlscm"]


def _safe_name(name: str | None) -> str:
    """Convert arbitrary column/unit names into FLAML/sklearn-friendly tokens."""
    if name is None:
        return ""
    s = re.sub(r"_+", "_", re.sub(r"\W+", "_", str(name))).strip("_") or "_"
    return "_" + s if s[0].isdigit() else s


def _build_safe_map(cols: list[str]) -> dict[str, str]:
    """Build a collision-free one-to-one mapping from original names to safe tokens."""
    out: dict[str, str] = {}
    used: set[str] = set()
    for c in cols:
        base = cand = _safe_name(c)
        k = 1
        while cand in used:
            k += 1
            cand = f"{base}_{k}"
        used.add(cand)
        out[c] = cand
    return out


def mlscm(
    df: pd.DataFrame,
    date_col: str,
    outcome_col: str,
    unit_col: str,
    treated_unit: str,
    donors: list[str],
    cutoff_date: str,
    backend: str = "flaml",
    model_config: dict[str, Any] | None = None,
    split_method: str = "random",
    train_fraction: float = 1.0,
    seed: int = 7_654_321,
    verbose: bool = False,
) -> pd.DataFrame:
    """Experimental ML-Augmented Synthetic Control (FLAML AutoML over pre-period donor outcomes)."""
    warnings.warn(
        "mlscm() is experimental and lacks the causal guarantees of classic SCM. "
        "Prefer scm(), scm_abadie(), or scm_mcnnm() for inferential conclusions. "
        "See mlscm docstring Notes for details.",
        ExperimentalWarning,
        stacklevel=2,
    )
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col])
    cutoff_ts = pd.to_datetime(cutoff_date)

    panel = (
        work[work[unit_col].isin(set(donors) | {treated_unit})]
        .pivot_table(index=date_col, columns=unit_col, values=outcome_col, aggfunc="mean")
        .sort_index()
    )
    if treated_unit not in panel.columns:
        raise ValueError(f"Treated unit '{treated_unit}' not found in panel.")
    donor_units = [u for u in donors if u in panel.columns and u != treated_unit]
    if not donor_units:
        raise ValueError("No valid donors available.")

    col_map = _build_safe_map(list(panel.columns))
    panel_safe = panel.rename(columns=col_map)
    treated_safe = col_map[treated_unit]
    donors_safe = [col_map[u] for u in donor_units]
    pre_panel_safe = panel_safe[panel_safe.index < cutoff_ts]

    log.info(
        "ML-SCM training on pre-period: %d dates, donors=%d (backend=%s)",
        pre_panel_safe.shape[0],
        len(donors_safe),
        backend,
    )
    _, model = build_model(
        df=pre_panel_safe,
        target=treated_safe,
        backend=backend,
        covariates=donors_safe,
        split_method=split_method,
        train_fraction=train_fraction,
        model_config=model_config,
        seed=seed,
        verbose=verbose,
    )
    synth_all = pd.Series(
        ml_predict(model, panel_safe[donors_safe]), index=panel_safe.index, name="synthetic"
    )
    out = _build_synthetic_df(panel.index, panel[treated_unit], synth_all)
    out.index.name = date_col
    log.info("ML-SCM completed: %d timestamps (%s..%s)", len(out), out.index.min(), out.index.max())
    return out
