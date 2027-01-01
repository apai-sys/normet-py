"""Zero-shot deweathering, counterfactual projection, and rollout paths for ChronosEstimator."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..utils.prepare import _CALENDAR_ENCODERS
from ._icn_pool import _lhs_index_matrix, _weather_rank_order
from .calibration import QuantileCalibration, calibrate_quantiles


def _est() -> Any:
    from . import estimator

    return estimator


@dataclass
class CounterfactualResult:
    """Container for probabilistic counterfactual evaluation results."""

    observed: pd.Series
    counterfactual_p50: pd.Series
    counterfactual_p10: pd.Series
    counterfactual_p90: pd.Series
    absolute_impact_p50: pd.Series
    relative_impact_pct_p50: pd.Series
    pre_intervention_bias_pct: float
    summary: dict[str, Any] = field(default_factory=dict)
    calibration: QuantileCalibration | None = None

    def to_dataframe(self) -> pd.DataFrame:
        """Convert counterfactual time series to a unified DataFrame."""
        return pd.DataFrame(
            {
                "observed": self.observed,
                "counterfactual_p50": self.counterfactual_p50,
                "counterfactual_p10": self.counterfactual_p10,
                "counterfactual_p90": self.counterfactual_p90,
                "impact_p50": self.absolute_impact_p50,
                "impact_pct_p50": self.relative_impact_pct_p50,
            },
            index=self.observed.index,
        )

    def to_normet_frame(self) -> pd.DataFrame:
        """Return the projection on :func:`normet.normalise`'s schema."""
        return _est().to_normet_frame(
            self.to_dataframe(),
            point_col="counterfactual_p50",
            quantile_cols={0.1: "counterfactual_p10", 0.9: "counterfactual_p90"},
        )

    def to_scm_frame(self) -> pd.DataFrame:
        """Return the projection on :func:`normet.run_scm`'s panel-effect schema."""
        idx = self.observed.index
        return pd.DataFrame(
            {
                "observed": self.observed.to_numpy(),
                "synthetic": self.counterfactual_p50.reindex(idx).to_numpy(),
                "effect": self.absolute_impact_p50.reindex(idx).to_numpy(),
                "lower": self.counterfactual_p10.reindex(idx).to_numpy(),
                "upper": self.counterfactual_p90.reindex(idx).to_numpy(),
            },
            index=pd.Index(idx, name="date"),
        )


def _prepare_roll_cov(
    context: pd.DataFrame, cols: Sequence[str], past_only_cols: Sequence[str]
) -> pd.DataFrame:
    cov_hist = context[[*cols, *past_only_cols]].copy()
    for c in past_only_cols:
        if not _est()._is_categorical(cov_hist[c]):
            cov_hist[c] = cov_hist[c].astype(np.float32)
    return cov_hist


def _append_step_cov(
    cov_hist: pd.DataFrame, future: pd.DataFrame, cols: Sequence[str], past_only_cols: Sequence[str]
) -> pd.DataFrame:
    if not past_only_cols:
        return pd.concat([cov_hist, future[list(cols)]])
    step_cov = future[list(cols)].copy()
    for c in past_only_cols:
        step_cov[c] = (
            pd.Series([None] * len(future), index=future.index, dtype=object)
            if _est()._is_categorical(cov_hist[c])
            else np.full(len(future), np.nan, dtype=np.float32)
        )
    return pd.concat([cov_hist, step_cov[[*cols, *past_only_cols]]])


def deweather(
    self: Any,
    df: pd.DataFrame,
    target: str,
    met_features: Sequence[str] | None = None,
    n_samples: int = 20,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    random_state: int | None = None,
    schema: str = "chronos",
    *,
    head: str = "backcast",
    point_estimate: str = "mean",
    burn_in: int | None = None,
    min_context: int | None = None,
) -> pd.DataFrame:
    """Meteorological normalisation by marginalising over resampled weather.

    The estimand is ``DW_t = E_{W'}[ E[Y_t | C_t, W_t = W'] ]``, the
    definition the ML backends use. The record is split into blocks of
    ``prediction_length`` rows. Chronos is conditioned on each block's
    observed context, which carries the target and its real meteorology. The
    block's own meteorology is then redrawn ``n_samples`` times, hour by hour,
    from the record. The context keeps its real ``(y, met)`` pairs, and those
    pairs are where a zero-shot Chronos learns the met effect.

    Parameters
    ----------
    burn_in
        Hours before each block that are also given the redrawn weather, then
        discarded; the context ends that many hours early. ``None`` (the
        default) takes 24 h, or a quarter of ``context_length`` if that is
        shorter. ``0`` turns the burn-in off.

        A concentration that responds to accumulated weather, such as a
        stagnation build-up, starts each block from the state the *real*
        recent weather left. The estimand needs that recent weather redrawn
        too. On a synthetic series that responds to a 12 h moving average
        of the driver, the hourly RMSE fell from 4.99 to 2.18 with a 24 h
        burn-in, and the 30-day error's spread fell from 1.17 to 0.50. With
        an instantaneous response the cost is the longer horizon: about 2%
        on the hourly RMSE.
    min_context
        The shortest history a forward block may start from. ``None`` (the
        default) means one week, 168 rows, or ``context_length`` if that is
        shorter. Pass ``context_length`` for the former behaviour. Rows after
        the first ``min_context`` are projected forwards from whatever
        history they have, and only the rows before it are left to ``head``.

        Forward projection keeps the response's causal direction, which a
        backcast reverses. On a series that responds to a 12 h moving
        average of its driver, rows 168-1024 had an RMSE of 9.58 when
        backcast and 2.13 when projected forwards from their short history.
        Rows after 1024 scored 1.94, against 2.18 before. With an
        instantaneous response the forward head matched or beat the
        backcast: 5.98 against 6.24.
    head
        The first ``min_context`` rows (one week by default) have no
        full history to condition on.

        * ``"backcast"`` (the default) projects them backwards, on the
          time-reversed record, from the rows that follow. ICN's reverse pass
          does the same. Reversal turns a response's lags into leads, so
          where the concentration builds up over hours the backcast rows are
          poorer than the forward ones (RMSE about twice as large on the
          synthetic series above), though still better than copying the
          observations.
        * ``"observed"`` copies the observations, the former behaviour. Those
          rows are then not de-weathered at all.
        * ``"nan"`` leaves them missing.
    point_estimate
        ``"mean"`` (the default) sets ``normalised`` to ``dew_mean``, the
        expectation over the weather draws. It integrates each draw's quantile
        grid, with exponential tails beyond the outer knots.

        ``"median"`` sets it to ``dew_p50``, the median of the mixture. For a
        right-skewed pollutant that sits below the mean, so it does not match
        the ML backends.

    Returns
    -------
    A frame with these columns:

    * ``observed``;
    * ``dew_mean``;
    * ``dew_pNN`` for each requested quantile. These are quantiles of the
      weather mixture ``(1/K) sum_k F_k``, the predictive law of ``Y`` once
      the weather is integrated out. They are not the average of each draw's
      quantiles, which is narrower.

    With ``schema="normet"``, the frame is renamed onto
    ``observed/normalised/qNNN``. ``attrs["seeded_rows"]`` counts the leading
    rows that hold copied observations rather than projections.
    """
    if schema not in ("chronos", "normet"):
        raise ValueError(f"schema must be 'chronos' or 'normet', got {schema!r}")
    if head not in ("backcast", "observed", "nan"):
        raise ValueError(f"head must be 'backcast', 'observed' or 'nan', got {head!r}")
    if burn_in is None:
        burn = min(24, self.context_length // 4)
    elif isinstance(burn_in, bool) or not 0 <= int(burn_in) < self.context_length:
        raise ValueError(
            f"burn_in must be None or between 0 and context_length - 1, got {burn_in!r}"
        )
    else:
        burn = int(burn_in)
    if point_estimate not in ("mean", "median"):
        raise ValueError(f"point_estimate must be 'mean' or 'median', got {point_estimate!r}")
    from ._quantile_math import mixture_quantiles, quantile_grid_mean

    self._check_index(df.index)
    rng = np.random.default_rng(random_state)
    cols = self._resolve_covariates(df, target)
    if met_features is not None:
        met = list(dict.fromkeys(met_features))
        if target in met:
            raise ValueError(f"target column {target!r} cannot be in met_features")
        missing_met = [c for c in met if c not in df.columns]
        if missing_met:
            raise KeyError(f"met_features absent from frame: {missing_met}")
    else:
        met = [c for c in cols if c not in _CALENDAR_ENCODERS]
    n, ctx, step = len(df), self.context_length, self.prediction_length
    levels = np.asarray(self.quantile_levels, dtype=float)
    q_arr = np.asarray([float(q) for q in quantiles], dtype=float)
    if np.any((q_arr <= 0.0) | (q_arr >= 1.0)):
        raise ValueError(f"quantiles must lie strictly in (0, 1), got {tuple(quantiles)!r}")

    def _dew_col_name(q: float) -> str:
        pct = float(q) * 100.0
        rounded = round(pct)
        return f"dew_p{int(rounded)}" if abs(pct - rounded) <= 1e-9 else f"dew_p{pct:g}"

    col_names = [_dew_col_name(float(q)) for q in q_arr]
    if len(set(col_names)) != len(col_names):
        raise ValueError(f"quantiles map to duplicate column names: {tuple(quantiles)!r}")
    need_extra_p50 = point_estimate == "median" and not np.any(np.abs(q_arr - 0.5) <= 1e-9)
    q_eval = np.append(q_arr, 0.5) if need_extra_p50 else q_arr
    p50_idx = len(q_eval) - 1 if need_extra_p50 else int(np.argmin(np.abs(q_arr - 0.5)))

    obs = df[target].to_numpy()
    mean_out = np.full(n, np.nan)
    q_out = np.full((len(q_eval), n), np.nan)
    if min_context is not None and not 1 <= int(min_context) <= ctx:
        raise ValueError(f"min_context must be between 1 and context_length, got {min_context!r}")
    start = min(168, ctx) if min_context is None else int(min_context)
    head_n = min(start, n)
    if head == "observed":
        mean_out[:head_n], q_out[:, :head_n] = obs[:head_n], obs[:head_n]

    fwd = [(s, min(s + step, n)) for s in range(start, n, step) if s >= 1]
    bwd_start = max(1, n - head_n)
    bwd = (
        [(s, min(s + step, n)) for s in range(bwd_start, n, step)]
        if (head == "backcast" and n >= 2 and bwd_start < n)
        else []
    )

    def cut_of(s: int) -> int:
        return min(s, max(1, s - burn))

    def skipped_of(target: np.ndarray, spans: list[tuple[int, int]], what: str) -> set:
        shifted = self._blocks_without_context(
            target, [(cut_of(s), e) for s, e in spans], what, raise_if_all=False
        )
        return {(s, e) for s, e in spans if (cut_of(s), e) in shifted}

    skip_f = skipped_of(obs, fwd, "de-weathering")
    skip_b = skipped_of(obs[::-1], bwd, "backcast de-weathering")
    if (fwd or bwd) and len(skip_f) + len(skip_b) == len(fwd) + len(bwd):
        raise self._no_context_error("de-weathering")
    met_vals = df[met].to_numpy() if met else None
    eff_samples = n_samples if met else 1
    met_pool_ref: np.ndarray | int | None = (
        (_weather_rank_order(met_vals) if eff_samples > 1 else n) if met_vals is not None else None
    )

    def project(
        frame: pd.DataFrame, spans: list[tuple[int, int]], skipped: set, flip: bool
    ) -> None:
        for s, e in spans:
            if (s, e) in skipped:
                continue
            cut = cut_of(s)
            past, future = frame.iloc[max(0, cut - ctx) : cut], frame.iloc[cut:e]
            hist = past[target].to_numpy()
            idx_mat = (
                _lhs_index_matrix(met_pool_ref, eff_samples, len(future), rng)
                if met_pool_ref is not None
                else None
            )
            draws = []
            for done in range(0, eff_samples, self.batch_size):
                items = []
                for j in range(done, min(done + self.batch_size, eff_samples)):
                    if met_vals is None or idx_mat is None:
                        items.append((hist, past, future))
                        continue
                    sf = future.copy()
                    sf[met] = met_vals[idx_mat[j]]
                    items.append((hist, past, sf))
                draws.append(self._forecast_blocks(items, cols, e - cut))
            # (K, levels, h); the burn-in hours are dropped
            burn_eff = s - cut
            assert burn_eff >= 0, f"Invalid negative burn_in offset {burn_eff} (s={s}, cut={cut})"
            blk = np.concatenate(draws, axis=0).astype(np.float64)[..., burn_eff:]
            rows = (n - 1 - np.arange(s, e)) if flip else np.arange(s, e)
            if blk.shape[-1] != len(rows):
                raise RuntimeError(
                    f"Forecast horizon mismatch: got {blk.shape[-1]} steps for {len(rows)} target rows."
                )
            mean_out[rows] = quantile_grid_mean(blk, levels).mean(axis=0)
            q_out[:, rows] = mixture_quantiles(blk, levels, q_eval)

    project(df, fwd, skip_f, flip=False)
    if bwd:
        project(df.iloc[::-1], bwd, skip_b, flip=True)

    out = pd.DataFrame(
        {
            "observed": obs,
            "dew_mean": mean_out,
            **{col_names[i]: q_out[i] for i in range(len(q_arr))},
        },
        index=df.index,
    )
    seeded = head_n if head == "observed" else 0
    if schema == "chronos":
        out.attrs["seeded_rows"] = seeded
        return out
    work_out = out.assign(_dew_p50_internal=q_out[p50_idx]) if need_extra_p50 else out
    pt_col = (
        "dew_mean"
        if point_estimate == "mean"
        else ("_dew_p50_internal" if need_extra_p50 else col_names[p50_idx])
    )
    res = _est().to_normet_frame(
        work_out,
        point_col=pt_col,
        quantile_cols={q: col_names[i] for i, q in enumerate(quantiles)},
    )
    res.attrs["seeded_rows"] = seeded
    return res


def covariate_sensitivity(
    self: Any,
    df: pd.DataFrame,
    target: str,
    anchor: pd.Timestamp | str,
    horizon: int | None = None,
    met_features: Sequence[str] | None = None,
    random_state: int | None = None,
) -> dict[str, float]:
    """Diagnose whether the forecast responds to future meteorology perturbations."""
    rng = np.random.default_rng(random_state)
    cols = self._resolve_covariates(df, target)
    if met_features is not None:
        met = list(dict.fromkeys(met_features))
        if target in met:
            raise ValueError(f"target column {target!r} cannot be in met_features")
        missing_met = [c for c in met if c not in df.columns]
        if missing_met:
            raise KeyError(f"met_features absent from frame: {missing_met}")
    else:
        met = [c for c in cols if c not in _CALENDAR_ENCODERS]
    at, h = pd.Timestamp(anchor), int(horizon or self.prediction_length)
    past, future = (
        df.loc[df.index < at].iloc[-self.context_length :],
        df.loc[df.index >= at].iloc[:h],
    )
    shuffled = future.copy()
    for c in met:
        shuffled[c] = rng.permutation(future[c].to_numpy())
    hist = past[target].to_numpy()
    blocks = self._forecast_blocks(
        [(hist, past, future), (hist, past, shuffled)], cols, len(future)
    )
    base, alt = blocks[0][self._q_index(0.5)], blocks[1][self._q_index(0.5)]
    delta, denom = np.abs(base - alt), float(np.mean(np.abs(base))) or 1.0
    return {
        "mean_abs_shift": float(delta.mean()),
        "max_abs_shift": float(delta.max()),
        "pct_of_prediction": float(100.0 * delta.mean() / denom),
    }


def prepare_cf_split(
    self: Any,
    df: pd.DataFrame,
    target: str | Sequence[str],
    intervention_date: str | pd.Timestamp,
    features: Sequence[str] | None,
    quantiles: Sequence[float],
    validation_hours: int,
    max_horizon: int | None,
    past_only_covariates: Sequence[str] | None,
    rollout: str,
) -> tuple[pd.Timestamp, tuple[float, ...], list[str], list[str], pd.DataFrame, pd.DataFrame]:
    if rollout not in ("median", "quantile", "paths"):
        raise ValueError(f"rollout must be 'median', 'quantile' or 'paths', got {rollout!r}")
    if rollout == "paths" and not isinstance(target, str):
        raise ValueError("rollout='paths' is single-target; use 'quantile' or 'median' here.")
    self._check_index(df.index)
    interv, qs = pd.to_datetime(intervention_date), tuple(sorted(float(q) for q in quantiles))
    if len(qs) < 3 or 0.5 not in qs:
        raise ValueError(
            f"`quantiles` must name at least three levels with the median 0.5 among them, e.g. (0.1, 0.5, 0.9); got {tuple(quantiles)!r}."
        )
    cols, past_only_cols = self._resolve_cols(df, target, features, past_only_covariates)
    pre, post = df.loc[df.index < interv], df.loc[df.index >= interv]
    if post.empty:
        raise ValueError("no post-intervention data after intervention_date")
    if len(pre) < self.context_length + validation_hours:
        raise ValueError(
            f"need at least {self.context_length + validation_hours} pre-intervention hours, got {len(pre)}"
        )
    if max_horizon is not None:
        post = post.iloc[: int(max_horizon)]
    return interv, qs, cols, past_only_cols, pre, post


def build_cf_result(
    full_obs: pd.Series,
    post_obs: pd.Series,
    val_obs: np.ndarray,
    val_p50: np.ndarray,
    proj: dict[float, np.ndarray],
    qs: tuple[float, ...],
    interv: pd.Timestamp,
    validation_hours: int,
    calibration: QuantileCalibration | None = None,
    extra_summary: dict[str, Any] | None = None,
) -> CounterfactualResult:
    ok = np.isfinite(val_obs)
    bias_pct = (
        float(100.0 * np.mean(val_p50[ok] - val_obs[ok]) / max(abs(np.mean(val_obs[ok])), 1e-6))
        if ok.any()
        else float("nan")
    )
    p50 = pd.Series(proj[0.5], index=post_obs.index)
    p10, p90 = (
        pd.Series(proj[qs[0]], index=post_obs.index),
        pd.Series(proj[qs[-1]], index=post_obs.index),
    )
    impact = post_obs - p50
    impact_pct = 100.0 * impact / p50.where(p50.abs() > 1e-6)
    obs_v = post_obs.to_numpy(dtype=float)
    p50_v = p50.to_numpy(dtype=float)
    p10_v = p10.to_numpy(dtype=float)
    p90_v = p90.to_numpy(dtype=float)
    valid_pt = np.isfinite(obs_v) & np.isfinite(p50_v)
    if np.any(valid_pt):
        mean_obs = float(np.mean(obs_v[valid_pt]))
        mean_bau = float(np.mean(p50_v[valid_pt]))
        net_imp = float(np.mean(obs_v[valid_pt] - p50_v[valid_pt]))
        net_imp_pct = float(100.0 * net_imp / max(abs(mean_bau), 1e-6))
        r_obs: float = round(mean_obs, 3)
        r_bau: float = round(mean_bau, 3)
        r_imp: float = round(net_imp, 3)
        r_pct: float = round(net_imp_pct, 3)
    else:
        r_obs = r_imp = r_pct = float("nan")
        r_bau = round(float(np.nanmean(p50_v)), 3) if np.any(np.isfinite(p50_v)) else float("nan")
    valid_band = np.isfinite(obs_v) & np.isfinite(p10_v) & np.isfinite(p90_v)
    frac_out = (
        round(
            float(
                np.mean(
                    (obs_v[valid_band] < p10_v[valid_band])
                    | (obs_v[valid_band] > p90_v[valid_band])
                )
            ),
            3,
        )
        if np.any(valid_band)
        else float("nan")
    )
    summary: dict[str, Any] = {
        "intervention_date": str(interv),
        "post_intervention_hours": int(len(post_obs)),
        "valid_post_hours": int(valid_pt.sum()),
        "mean_observed": r_obs,
        "mean_counterfactual_bau": r_bau,
        "net_impact": r_imp,
        "net_impact_pct": r_pct,
        "pre_intervention_bias_pct": round(bias_pct, 3),
        "fraction_outside_interval": frac_out,
        "validation_hours": int(validation_hours),
    }
    if extra_summary:
        summary.update(extra_summary)
    if calibration is not None:
        summary.update({"calibrated": True, "calibration": str(calibration)})
    return CounterfactualResult(
        observed=full_obs,
        counterfactual_p50=p50,
        counterfactual_p10=p10,
        counterfactual_p90=p90,
        absolute_impact_p50=impact,
        relative_impact_pct_p50=impact_pct,
        pre_intervention_bias_pct=bias_pct,
        summary=summary,
        calibration=calibration,
    )


def counterfactual(
    self: Any,
    df: pd.DataFrame,
    target: str,
    intervention_date: str | pd.Timestamp,
    features: Sequence[str] | None = None,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    validation_hours: int = 720,
    max_horizon: int | None = None,
    calibrated: bool = False,
    *,
    past_only_covariates: Sequence[str] | None = None,
    rollout: str = "median",
    n_paths: int = 16,
    random_state: int | None = 0,
) -> CounterfactualResult:
    """Business-as-usual counterfactual projection across an intervention.

    ``rollout`` sets how blocks beyond the first ``prediction_length`` are
    projected.

    * ``"median"`` appends each block's median to the context. The point
      path is the median path. Every later block's band, however, is
      conditional on that path, so it leaves out the earlier blocks'
      uncertainty and is too narrow over a long horizon.
    * ``"paths"`` projects ``n_paths`` Monte-Carlo paths. Each path appends
      a draw from its own predictive law: one quantile level per block,
      held for the whole block, so the draw is comonotone within it. The
      band at each block is the mixture of the paths' laws, so the
      uncertainty propagates. This costs about ``n_paths`` times
      ``"median"``. With ``calibrated=True`` the one-block calibration is
      applied to each step before the draw, which is the horizon it was
      fitted at.
    * ``"quantile"`` asks the pipeline for the whole horizon in one call.
    """
    interv, qs, cols, past_only_cols, pre, post = self._prepare_cf_split(
        df,
        target,
        intervention_date,
        features,
        quantiles,
        validation_hours,
        max_horizon,
        past_only_covariates,
        rollout,
    )
    calibration: QuantileCalibration | None = None
    if calibrated:
        cal_est: Any = self
        if past_only_covariates is not None:
            base_est = self

            class _PastOnlyAdapter:
                def __init__(self, po: list[str]) -> None:
                    self._po, self.prediction_length, self.context_length = (
                        po,
                        base_est.prediction_length,
                        base_est.context_length,
                    )

                def predict_quantiles(
                    self,
                    frame: pd.DataFrame,
                    tgt: str,
                    anchor: pd.Timestamp | str,
                    *,
                    horizon: int | None = None,
                    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
                    covariates: Sequence[str] | None = None,
                ) -> pd.DataFrame:
                    return base_est.predict_quantiles(
                        frame,
                        tgt,
                        anchor,
                        horizon=horizon,
                        quantiles=quantiles,
                        covariates=covariates,
                        past_only_covariates=self._po,
                    )

            cal_est = _PastOnlyAdapter(past_only_cols)
        calibration = calibrate_quantiles(
            cal_est, pre, target, interv, quantiles=quantiles, covariates=cols
        ).calibration

    val, val_ctx = pre.iloc[-validation_hours:], pre.iloc[:-validation_hours]
    q50, i_q = {0.5: self._q_index(0.5)}, {q: self._q_index(q) for q in qs}
    if rollout == "quantile":
        val_p50 = self._project_native(
            val_ctx, val, target, cols, past_only_cols, q50, calibration
        )[0.5]
        proj = self._project_native(pre, post, target, cols, past_only_cols, i_q, calibration)
    elif rollout == "paths":
        rng = np.random.default_rng(random_state)
        val_p50 = self._roll_paths(
            val_ctx, val, target, cols, (0.5,), calibration, past_only_cols, n_paths, rng
        )[0.5]
        proj = self._roll_paths(
            pre, post, target, cols, qs, calibration, past_only_cols, n_paths, rng
        )
    else:
        val_p50 = self._roll_forward(
            val_ctx, val, target, cols, q50, calibration, past_only_cols=past_only_cols
        )[0.5]
        proj = self._roll_forward(
            pre, post, target, cols, i_q, calibration, past_only_cols=past_only_cols
        )
    res = self._build_cf_result(
        df[target],
        post[target],
        val[target].to_numpy(dtype=float),
        val_p50,
        proj,
        qs,
        interv,
        validation_hours,
        calibration=calibration,
        extra_summary=(
            None
            if rollout == "median"
            else {
                "rollout": rollout,
                **({"n_paths": int(n_paths)} if rollout == "paths" else {}),
            }
        ),
    )
    _est().log.info(
        "counterfactual %s: effect %.2f%% against a pre-intervention bias of %.2f%%",
        interv.date(),
        res.summary["net_impact_pct"],
        res.pre_intervention_bias_pct,
    )
    return res


def counterfactual_multivariate(
    self: Any,
    df: pd.DataFrame,
    targets: Sequence[str],
    intervention_date: str | pd.Timestamp,
    features: Sequence[str] | None = None,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    validation_hours: int = 720,
    max_horizon: int | None = None,
    *,
    past_only_covariates: Sequence[str] | None = None,
    rollout: str = "quantile",
) -> dict[str, CounterfactualResult]:
    """Joint multivariate counterfactual BAU projection across correlated species."""
    target_list = self._validate_mv_targets(
        df, targets, "counterfactual_multivariate", "counterfactual()"
    )
    interv, qs, cols, past_only_cols, pre, post = self._prepare_cf_split(
        df,
        target_list,
        intervention_date,
        features,
        quantiles,
        validation_hours,
        max_horizon,
        past_only_covariates,
        rollout,
    )
    val, val_ctx = pre.iloc[-validation_hours:], pre.iloc[:-validation_hours]
    q50, i_q = {0.5: self._q_index(0.5)}, {q: self._q_index(q) for q in qs}
    if rollout == "quantile":
        val_p50_list = self._project_native_multivariate(
            val_ctx, val, target_list, cols, past_only_cols, q50
        )
        proj_list = self._project_native_multivariate(
            pre, post, target_list, cols, past_only_cols, i_q
        )
    else:
        val_p50_list = self._roll_forward_multivariate(
            val_ctx, val, target_list, cols, q50, past_only_cols=past_only_cols
        )
        proj_list = self._roll_forward_multivariate(
            pre, post, target_list, cols, i_q, past_only_cols=past_only_cols
        )
    extra = {"rollout": rollout, "multivariate_targets": list(target_list)}
    return {
        tgt: self._build_cf_result(
            df[tgt],
            post[tgt],
            val[tgt].to_numpy(dtype=float),
            val_p50_list[i][0.5],
            proj_list[i],
            qs,
            interv,
            validation_hours,
            extra_summary=extra,
        )
        for i, tgt in enumerate(target_list)
    }


def project_native_multivariate(
    self: Any,
    context: pd.DataFrame,
    horizon_frame: pd.DataFrame,
    targets: Sequence[str],
    cols: Sequence[str],
    past_only_cols: Sequence[str],
    q_index: dict[float, int],
) -> list[dict[float, np.ndarray]]:
    self._check_index(context.index)
    self._check_index(horizon_frame.index)
    past = context.iloc[-self.context_length :]
    stacked = np.stack([past[t].to_numpy(dtype=np.float32) for t in targets])
    block = self._predict_single_mv(
        stacked,
        past,
        horizon_frame,
        cols,
        past_only_cols,
        len(horizon_frame),
        len(targets),
        limit_prediction_length=False,
    )
    return [{q: block[i, qi].copy() for q, qi in q_index.items()} for i in range(len(targets))]


def roll_forward_multivariate(
    self: Any,
    context: pd.DataFrame,
    horizon_frame: pd.DataFrame,
    targets: Sequence[str],
    cols: Sequence[str],
    q_index: dict[float, int],
    past_only_cols: Sequence[str] = (),
) -> list[dict[float, np.ndarray]]:
    self._check_index(context.index)
    self._check_index(horizon_frame.index)
    hist = np.stack([context[t].to_numpy(dtype=np.float32) for t in targets])
    cov_hist = _prepare_roll_cov(context, cols, past_only_cols)
    out = [{q: np.zeros(len(horizon_frame)) for q in q_index} for _ in targets]
    step, i50 = self.prediction_length, self._q_index(0.5)
    for s in range(0, len(horizon_frame), step):
        e = min(s + step, len(horizon_frame))
        future = horizon_frame.iloc[s:e]
        block = self._predict_single_mv(
            hist[:, -self.context_length :],
            cov_hist.iloc[-self.context_length :],
            future,
            cols,
            past_only_cols,
            len(future),
            len(targets),
        )
        for i in range(len(targets)):
            for q, qi in q_index.items():
                out[i][q][s:e] = block[i, qi]
        hist = np.concatenate([hist, np.asarray(block[:, i50, :], dtype=np.float32)], axis=1)
        cov_hist = _append_step_cov(cov_hist, future, cols, past_only_cols)
    return out


def project_native(
    self: Any,
    context: pd.DataFrame,
    horizon_frame: pd.DataFrame,
    target: str,
    cols: Sequence[str],
    past_only_cols: Sequence[str],
    q_index: dict[float, int],
    calibration: QuantileCalibration | None = None,
) -> dict[float, np.ndarray]:
    self._check_index(context.index)
    self._check_index(horizon_frame.index)
    past = context.iloc[-self.context_length :]
    hist = past[target].to_numpy(dtype=np.float32)
    self._check_context(hist)
    raw = self._predict_raw(
        [self._make_input(hist, past, horizon_frame, cols, past_only_cols=past_only_cols)],
        len(horizon_frame),
        limit_prediction_length=False,
    )
    if len(raw) != 1:
        raise RuntimeError(f"pipeline returned {len(raw)} forecasts for 1 input")
    block = np.asarray(raw[0][0], dtype=float)
    if calibration is not None:
        block = calibration.rescale_block(block, self._q_index)
    return {q: block[qi].copy() for q, qi in q_index.items()}


def roll_forward(
    self: Any,
    context: pd.DataFrame,
    horizon_frame: pd.DataFrame,
    target: str,
    cols: Sequence[str],
    q_index: dict[float, int],
    calibration: QuantileCalibration | None = None,
    past_only_cols: Sequence[str] = (),
) -> dict[float, np.ndarray]:
    self._check_index(context.index)
    self._check_index(horizon_frame.index)
    hist = context[target].to_numpy(dtype=np.float32)
    cov_hist = _prepare_roll_cov(context, cols, past_only_cols)
    out = {q: np.zeros(len(horizon_frame)) for q in q_index}
    for s in range(0, len(horizon_frame), self.prediction_length):
        e = min(s + self.prediction_length, len(horizon_frame))
        future = horizon_frame.iloc[s:e]
        block = self._forecast_block(
            hist[-self.context_length :],
            cov_hist.iloc[-self.context_length :],
            future,
            cols,
            past_only_cols=past_only_cols,
        )
        if calibration is not None:
            block = calibration.rescale_block(block, self._q_index)
        for q, qi in q_index.items():
            out[q][s:e] = block[qi]
        hist = np.concatenate([hist, block[q_index[0.5]].astype(np.float32)])
        cov_hist = _append_step_cov(cov_hist, future, cols, past_only_cols)
    return out


def roll_paths(
    self: Any,
    context: pd.DataFrame,
    horizon_frame: pd.DataFrame,
    target: str,
    cols: Sequence[str],
    levels_out: Sequence[float],
    calibration: QuantileCalibration | None,
    past_only_cols: Sequence[str],
    n_paths: int,
    rng: np.random.Generator,
) -> dict[float, np.ndarray]:
    """Monte-Carlo sample-path rollout. The band at each block is the mixture over the paths."""
    from ._quantile_math import eval_quantile_function, mixture_quantiles

    if int(n_paths) < 2:
        raise ValueError(f"n_paths must be at least 2, got {n_paths}")
    self._check_index(context.index)
    self._check_index(horizon_frame.index)
    levels = np.asarray(self.quantile_levels, dtype=float)
    q_out = np.asarray([float(q) for q in levels_out], dtype=float)
    hist0 = context[target].to_numpy(dtype=np.float32)
    hists = [hist0.copy() for _ in range(int(n_paths))]
    cov_hist = _prepare_roll_cov(context, cols, past_only_cols)
    out = {float(q): np.zeros(len(horizon_frame)) for q in q_out}
    for s in range(0, len(horizon_frame), self.prediction_length):
        e = min(s + self.prediction_length, len(horizon_frame))
        future = horizon_frame.iloc[s:e]
        past_cov = cov_hist.iloc[-self.context_length :]
        items = [(h[-self.context_length :], past_cov, future) for h in hists]
        parts = []
        for b0 in range(0, len(items), self.batch_size):
            chunk = items[b0 : b0 + self.batch_size]
            parts.append(
                self._forecast_blocks(chunk, cols, e - s, past_only_cols=past_only_cols)
                if past_only_cols
                else self._forecast_blocks(chunk, cols, e - s)
            )
        blk = np.concatenate(parts, axis=0).astype(np.float64)
        if calibration is not None:
            blk = np.stack([calibration.rescale_block(b, self._q_index) for b in blk])
        mix = mixture_quantiles(blk, levels, q_out)
        for i, q in enumerate(q_out):
            out[float(q)][s:e] = mix[i]
        u = rng.uniform(0.0, 1.0, size=len(hists))
        for k in range(len(hists)):
            draw = eval_quantile_function(blk[k], levels, u[k : k + 1])[0]
            hists[k] = np.concatenate([hists[k], draw.astype(np.float32)])
        cov_hist = _append_step_cov(cov_hist, future, cols, past_only_cols)
    return out


# -- thin delegates to in_context and operators --------------------------
