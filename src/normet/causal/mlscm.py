# src/normet/causal/mlscm.py
"""ML-augmented synthetic control (**experimental**, see :func:`mlscm`)."""

from __future__ import annotations

import re
import warnings
from typing import Any

import numpy as np
import pandas as pd

from ..model.predict import ml_predict
from ..model.train import build_model
from ..utils.logging import get_logger
from ._common import _build_synthetic_df, _holdout_blocks, solve_simplex_weights_fast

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
    base: str | None = "simplex",
) -> pd.DataFrame:
    """Experimental ML-augmented synthetic control: a linear donor base plus a learner.

    ``base="simplex"`` (the default) first fits an intercept plus simplex donor
    weights on the pre period, as synthetic control does. The learner is then
    trained on what that base leaves, predicting it from the donors' outcomes
    at the same time. The counterfactual is the base plus the learner's
    prediction over every period. ``base=None`` trains the learner on the
    treated unit's outcome itself, as before. ``backend`` and ``model_config``
    choose the learner as in :func:`normet.build_model`.

    ``pre_holdout=True`` adds an ``effect_holdout`` column. It holds the treated
    unit's pre-period effects, each predicted by a base and a learner fitted
    with its block (as long as the post period) left out.

    Notes
    -----
    The method is experimental and lacks the causal guarantees of classic SCM.

    **The base.** A tree learner cannot extrapolate: where the donors leave the
    range they held before the cutoff, its prediction stays flat. The linear
    base carries the donors' common path there, and the learner only adds the
    departures from it. On null panels with AR(1) noise (phi = 0.7),
    persistent common factors and 20 donors, the ATT's RMSE was (60 panels):

    * linear panels: ``scm`` 0.30, learner alone 0.63, with the base 0.31;
    * panels where the treated unit is a strongly nonlinear function of a
      donor combination: ``scm`` 1.08, learner alone 0.37, with the base 0.55.

    Neither choice wins everywhere. Held-out pre-period error, by blocks or
    forward chaining, picked the base on 78-82 % of the nonlinear panels too,
    so it cannot choose; the base is the default because its worst case is
    smaller. On 100 linear panels it took the ATT's RMSE from 0.57 to 0.30.

    **Its error.** The learner is trained on the pre period and fits it
    closely. On 100 linear panels the in-sample pre-period RMSE was 0.63,
    against 1.16 after the cutoff (0.43 against 1.39 for the learner alone).
    The held-out effects of ``pre_holdout=True`` had an RMSE of 1.17.
    :func:`uncertainty_bands` asks for them, and
    :func:`conformal_effect_interval` uses them when present. Its ATT
    interval then covered 0.88, against 0.80 with the in-sample effects (100
    panels). The pointwise bands covered 0.944 and the jackknife ATT interval
    0.967 (60 panels).

    :func:`conformal_inference` refits base and learner on every period, so it
    fits the pre and post periods alike. Its test rejected a true null at 0.05
    with either base (120 panels).
    """
    warnings.warn(
        "mlscm() is deprecated and will be removed in 1.0.0; it lacks the causal factor-exchangeability and out-of-support "
        "extrapolation guarantees of synthetic control. Prefer deweathered_scm() for weather-"
        "confounded panels, or scm_ascm() / sdid() / scm_mcnnm() for causal inference.",
        DeprecationWarning,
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

    if base not in {"simplex", None}:
        raise ValueError(f"base must be 'simplex' or None, got {base!r}")
    log.info(
        "ML-SCM training on pre-period: %d dates, donors=%d (backend=%s, base=%s)",
        pre_panel_safe.shape[0],
        len(donors_safe),
        backend,
        base,
    )

    def _fit_predict(train: pd.DataFrame, X_pred: pd.DataFrame, verbose_fit: bool) -> np.ndarray:
        # The base, an intercept plus simplex donor weights, carries the donors' common
        # path and extrapolates it; the learner fits what the base leaves.
        y_tr = train[treated_safe].to_numpy(dtype=float)
        base_tr, base_pred = np.zeros(len(train)), np.zeros(len(X_pred))
        if base == "simplex":
            X_tr = train[donors_safe].to_numpy(dtype=float)
            ok = np.isfinite(y_tr) & np.all(np.isfinite(X_tr), axis=1)
            if int(ok.sum()) >= 3:
                X_ok, y_ok = X_tr[ok], y_tr[ok]
                w = solve_simplex_weights_fast(X_ok - X_ok.mean(axis=0), y_ok - y_ok.mean())
                intercept = float(np.mean(y_ok - X_ok @ w))
                base_tr = intercept + X_tr @ w
                base_pred = intercept + X_pred[donors_safe].to_numpy(dtype=float) @ w
        fit_df = train.copy()
        fit_df[treated_safe] = y_tr - base_tr
        _, model = build_model(
            df=fit_df,
            target=treated_safe,
            backend=backend,
            covariates=donors_safe,
            split_method=split_method,
            train_fraction=train_fraction,
            model_config=model_config,
            seed=seed,
            verbose=verbose_fit,
        )
        return base_pred + np.asarray(ml_predict(model, X_pred[donors_safe]), dtype=float)

    synth_all = pd.Series(
        _fit_predict(pre_panel_safe, panel_safe, verbose),
        index=panel_safe.index,
        name="synthetic",
    )
    out = _build_synthetic_df(panel.index, panel[treated_unit], synth_all)
    if pre_holdout:
        n_post = int((panel_safe.index >= cutoff_ts).sum())
        pre_rows = np.flatnonzero(pre_panel_safe[treated_safe].notna().to_numpy())
        held = np.full(len(panel_safe), np.nan)
        if pre_rows.size >= 4:
            for rows in _holdout_blocks(pre_rows, n_post if n_post > 0 else pre_rows.size // 4):
                train = pre_panel_safe.drop(index=pre_panel_safe.index[rows])
                block = pre_panel_safe.iloc[rows]
                held[rows] = block[treated_safe].to_numpy(dtype=float) - _fit_predict(
                    train, block, False
                )
        out["effect_holdout"] = held
    out.index.name = date_col
    log.info("ML-SCM completed: %d timestamps (%s..%s)", len(out), out.index.min(), out.index.max())
    return out
