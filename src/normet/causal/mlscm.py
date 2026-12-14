# src/normet/causal/mlscm.py
"""ML-augmented synthetic control (**experimental**, see :func:`mlscm`)."""

from __future__ import annotations

import re
import warnings
from typing import Any

import numpy as np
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
    pre_holdout: bool = False,
) -> pd.DataFrame:
    """Experimental ML-augmented synthetic control: an AutoML model of the treated unit on the donors.

    The model is trained on the pre period to predict the treated unit's outcome
    from the donors' outcomes at the same time. The counterfactual is its
    prediction over every period. ``backend`` and ``model_config`` choose the
    learner as in :func:`normet.build_model`.

    ``pre_holdout=True`` adds an ``effect_holdout`` column. It holds the treated
    unit's pre-period effects, each predicted by a model trained with its block
    (as long as the post period) left out.

    Notes
    -----
    The method is experimental and lacks the causal guarantees of classic SCM:

    * The model is not a convex combination of donors. A tree learner cannot
      extrapolate, so post-period donor values outside the pre-period range
      give a flat prediction.
    * The model is trained on the treated unit's pre-period outcomes and fits
      them closely. On null panels with AR(1) noise (phi = 0.7), persistent
      common factors and 20 donors (30 panels), the in-sample pre-period RMSE
      was 0.40 (0.04-0.65) against 1.27 after the cutoff. The in-sample
      residuals therefore understate the error variance about tenfold.
      The held-out effects of ``pre_holdout=True`` had an RMSE of 1.51 there,
      a slight overstatement. :func:`uncertainty_bands` asks for them, and
      :func:`conformal_effect_interval` uses them when present. Its ATT
      interval then covered 0.90, against 0.76 (100 panels), and the
      pointwise bands 0.95, against 0.92 (60 panels).
    * :func:`conformal_inference` refits the model on every period, so it
      fits the pre and post periods alike. Its test kept its size (0.05 at the
      truth, 60 panels).
    """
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
    if pre_holdout:
        n_post = int((panel_safe.index >= cutoff_ts).sum())
        pre_rows = np.flatnonzero(pre_panel_safe[treated_safe].notna().to_numpy())
        held = np.full(len(panel_safe), np.nan)
        block = int(max(1, min(n_post if n_post > 0 else pre_rows.size // 4, pre_rows.size // 2)))
        if pre_rows.size >= 4:
            for start in range(0, pre_rows.size, block):
                rows = pre_rows[start : start + block]
                train = pre_panel_safe.drop(index=pre_panel_safe.index[rows])
                _, fold_model = build_model(
                    df=train,
                    target=treated_safe,
                    backend=backend,
                    covariates=donors_safe,
                    split_method=split_method,
                    train_fraction=train_fraction,
                    model_config=model_config,
                    seed=seed,
                    verbose=False,
                )
                block_X = pre_panel_safe.iloc[rows][donors_safe]
                held[rows] = pre_panel_safe[treated_safe].to_numpy(dtype=float)[rows] - ml_predict(
                    fold_model, block_X
                )
        out["effect_holdout"] = held
    out.index.name = date_col
    log.info("ML-SCM completed: %d timestamps (%s..%s)", len(out), out.index.min(), out.index.max())
    return out
