"""Chronos attention attribution, in-context PDP, bidirectional imputation, and sensitivity callback."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ._op_scm_events import _find_nan_runs, _resolve_cal_and_base
from .calibration import CalibratedEstimator, QuantileCalibration
from .chronos import _to_numpy_f32
from .estimator import (
    ChronosEstimator,
    InsufficientContextError,
    _pipeline_family,
)

log = logging.getLogger("normet.foundation.operators")


def _resolve_q_triple(
    estimator: ChronosEstimator, quantiles: Sequence[float]
) -> tuple[int, int, int]:
    qs = sorted(float(q) for q in quantiles)
    if not qs:
        raise ValueError("quantiles must not be empty")
    return (
        estimator._q_index(qs[0]),
        estimator._q_index(0.5 if 0.5 in qs else qs[len(qs) // 2]),
        estimator._q_index(qs[-1]),
    )


def _norm_layer_idx(entry: Any, n_layers: int) -> int:
    if isinstance(entry, bool) or not isinstance(entry, int):
        raise ValueError(f"layer indices must be integers, got {entry!r}")
    idx = n_layers + entry if entry < 0 else entry
    if not (0 <= idx < n_layers):
        raise ValueError(f"layer index {entry} out of range for {n_layers} layers")
    return idx


def _resolve_layers(layers: str | int | Sequence[int], n_layers: int) -> list[int]:
    if n_layers < 1:
        raise RuntimeError(f"Expected at least 1 transformer layer, got {n_layers}")
    if isinstance(layers, str):
        if layers.lower() == "all":
            return list(range(n_layers))
        if layers.lower() == "last":
            return [n_layers - 1]
        raise ValueError(f"layers string must be 'all' or 'last', got {layers!r}")
    if isinstance(layers, bool):
        raise ValueError(f"layers must not be bool, got {layers!r}")
    if isinstance(layers, int):
        return [_norm_layer_idx(layers, n_layers)]
    if isinstance(layers, Sequence):
        out = list(dict.fromkeys(_norm_layer_idx(e, n_layers) for e in layers))
        if not out:
            raise ValueError("layers sequence must not be empty")
        return out
    raise ValueError(f"Unsupported layers selector: {layers!r}")


def _extract_attentions(
    pipe: Any, item: dict[str, Any], context_length: int, horizon: int, n_series_expected: int
) -> tuple[list[np.ndarray], list[np.ndarray], int, int, int]:
    if hasattr(pipe, "inspect_attentions"):
        raw_g, raw_t, n_ctx, n_out = pipe.inspect_attentions(item, horizon)
        return (
            [_to_numpy_f32(w).astype(np.float64) for w in raw_g],
            [_to_numpy_f32(w).astype(np.float64) for w in raw_t],
            int(n_ctx),
            int(n_out),
            int(getattr(pipe, "input_patch_size", 16)),
        )

    from ..utils._omp import import_torch

    torch = import_torch()
    from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode

    patch_out, cfg = int(pipe.model_output_patch_size), pipe.model.chronos_config
    n_out = min(math.ceil(horizon / patch_out), int(pipe.max_output_patches))
    batch = next(
        iter(
            Chronos2Dataset(
                [item],
                context_length=context_length,
                prediction_length=horizon,
                batch_size=max(1, n_series_expected + 1),
                output_patch_size=patch_out,
                mode=DatasetMode.TEST,
            )
        )
    )
    device = pipe.model.device
    context, group_ids, future_cov = (
        batch["context"].to(device=device, dtype=torch.float32),
        batch["group_ids"].to(device=device),
        batch["future_covariates"],
    )
    if future_cov is not None:
        future_cov = future_cov.to(device=device, dtype=torch.float32)
        output_size = n_out * patch_out
        if output_size > future_cov.shape[1]:
            future_cov = torch.cat(
                [
                    future_cov,
                    torch.full(
                        (future_cov.shape[0], output_size - future_cov.shape[1]),
                        float("nan"),
                        device=device,
                        dtype=future_cov.dtype,
                    ),
                ],
                dim=1,
            )
        elif output_size < future_cov.shape[1]:
            future_cov = future_cov[..., :output_size]
    with torch.no_grad():
        out = pipe.model(
            context=context,
            group_ids=group_ids,
            future_covariates=future_cov,
            num_output_patches=n_out,
            output_attentions=True,
        )
    if out.enc_group_self_attn_weights is None or out.enc_time_self_attn_weights is None:
        raise RuntimeError("Chronos model did not return encoder attention weights")
    g_list = [_to_numpy_f32(w).astype(np.float64) for w in out.enc_group_self_attn_weights]
    t_list = [_to_numpy_f32(w).astype(np.float64) for w in out.enc_time_self_attn_weights]
    return (
        g_list,
        t_list,
        int(g_list[0].shape[0]) - n_out - (1 if bool(getattr(cfg, "use_reg_token", True)) else 0),
        n_out,
        int(cfg.input_patch_size),
    )


def chronos_attention_attribution(
    estimator: ChronosEstimator,
    df: pd.DataFrame,
    target: str,
    anchor: pd.Timestamp | str,
    *,
    horizon: int | None = None,
    covariates: Sequence[str] | None = None,
    past_only_covariates: Sequence[str] | None = None,
    layers: str | int | Sequence[int] = "all",
) -> dict[str, Any]:
    """Inspect Chronos-2 white-box group and temporal attention weights at ``anchor``."""
    if target not in df.columns:
        raise KeyError(f"target column absent from frame: {target!r}")
    estimator._check_index(df.index)
    cols = (
        list(covariates)
        if covariates is not None
        else estimator._resolve_covariates(df, target, exclude=past_only_covariates or ())
    )
    past_only_cols = estimator._resolve_past_only_covariates(df, target, cols, past_only_covariates)
    past, future = estimator._window(
        df, pd.Timestamp(anchor), int(horizon or estimator.prediction_length)
    )
    hist = past[target].to_numpy(dtype=np.float32)
    estimator._check_context(hist)
    item = estimator._make_input(hist, past, future, cols, past_only_cols=past_only_cols)
    row_meta: list[tuple[str, str]] = (
        [(target, "target")]
        + [
            (c, "past_only")
            for c in sorted(
                c for c in item["past_covariates"] if c not in item["future_covariates"]
            )
        ]
        + [(c, "known_future") for c in sorted(item["future_covariates"])]
    )
    pipe = estimator._load_pipeline()
    if _pipeline_family(pipe) == "chronos-3":
        raise ValueError(
            "Attention attribution is a white-box Chronos-2 diagnostic: it builds the training-time Chronos2Dataset and reads the encoder's group/time attention "
            "weights. Chronos3Pipeline has no dataset class and a different forward signature, so construct the estimator with model_name='amazon/chronos-2' to inspect attention."
        )
    g_list, t_list, n_ctx, n_out, patch_in = _extract_attentions(
        pipe, item, estimator.context_length, len(future), len(row_meta)
    )
    layer_ids = _resolve_layers(layers, len(g_list))
    if int(g_list[0].shape[-1]) != len(row_meta):
        raise RuntimeError(
            f"Group attention variate count {g_list[0].shape[-1]} does not match expected series count {len(row_meta)}"
        )

    g_stack = np.stack([g_list[i] for i in layer_ids], axis=0)
    g_out = g_stack[:, -n_out:, :, 0, :].mean(axis=(0, 1, 2))
    g_ctx = g_stack[:, :n_ctx, :, 0, :].mean(axis=(0, 1, 2)) if n_ctx > 0 else np.zeros_like(g_out)
    shares = g_out / float(g_out.sum()) if float(g_out.sum()) > 0.0 else np.zeros_like(g_out)
    group_weights = (
        pd.DataFrame(
            [
                {
                    "variable": v,
                    "role": r,
                    "attention": float(a),
                    "share": float(sh),
                    "context_attention": float(ca),
                }
                for (v, r), a, sh, ca in zip(row_meta, g_out, shares, g_ctx, strict=True)
            ],
            columns=["variable", "role", "attention", "share", "context_attention"],
        )
        .sort_values("share", ascending=False)
        .reset_index(drop=True)
    )

    t_stack = np.stack([t_list[i] for i in layer_ids], axis=0)
    if n_ctx > 0:
        t_ctx = t_stack[:, 0, :, -n_out:, :n_ctx].mean(axis=(0, 1, 2))
        t_share = t_ctx / float(t_ctx.sum()) if float(t_ctx.sum()) > 0.0 else np.zeros_like(t_ctx)
        hist_len, left_pad = len(past), max(0, n_ctx * patch_in - len(past))
        time_weights = pd.DataFrame(
            [
                {
                    "patch_idx": p,
                    "date": past.index[
                        min(hist_len - 1, max(0, (p + 1) * patch_in - left_pad - 1))
                    ],
                    "attention": float(t_ctx[p]),
                    "share": float(t_share[p]),
                }
                for p in range(n_ctx)
            ],
            columns=["patch_idx", "date", "attention", "share"],
        )
    else:
        time_weights = pd.DataFrame(columns=["patch_idx", "date", "attention", "share"])
    return {
        "group_weights": group_weights,
        "time_weights": time_weights,
        "target_self_share": float(shares[0]),
        "covariate_share": float(np.clip(1.0 - float(shares[0]), 0.0, 1.0)),
        "n_layers": len(g_list),
        "layers": layer_ids,
        "num_context_patches": int(n_ctx),
        "num_output_patches": int(n_out),
    }


def _numeric_grid(
    series: pd.Series, quantile_range: tuple[float, float], grid_points: int
) -> np.ndarray | None:
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None
    lo, hi = np.quantile(vals, quantile_range)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return None
    return (
        np.array([float(lo)], dtype=float)
        if lo == hi
        else np.linspace(float(lo), float(hi), int(grid_points))
    )


def chronos_pdp(
    estimator: ChronosEstimator,
    df: pd.DataFrame,
    target: str,
    *,
    var_list: Sequence[str] | None = None,
    grid_points: int = 25,
    quantile_range: tuple[float, float] = (0.01, 0.99),
    n_anchors: int = 8,
    horizon: int | None = None,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    past_only_covariates: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compute future-only in-context Partial Dependence curves with Chronos."""
    if target not in df.columns:
        raise KeyError(f"target column absent from frame: {target!r}")
    estimator._check_index(df.index)
    if int(grid_points) < 2:
        raise ValueError(f"grid_points must be >= 2, got {grid_points}")
    if int(n_anchors) < 1:
        raise ValueError(f"n_anchors must be >= 1, got {n_anchors}")
    q_lo, q_hi = float(quantile_range[0]), float(quantile_range[1])
    if not (0.0 <= q_lo < q_hi <= 1.0):
        raise ValueError(f"quantile_range must satisfy 0 <= lo < hi <= 1, got {quantile_range!r}")

    cols = estimator._resolve_covariates(df, target, exclude=past_only_covariates or ())
    past_only_cols = estimator._resolve_past_only_covariates(df, target, cols, past_only_covariates)
    if var_list is not None:
        vars_for_pdp = [
            str(v)
            for v in var_list
            if str(v) in df.columns
            and str(v) != target
            and pd.api.types.is_numeric_dtype(df[str(v)])
        ]
        for v in vars_for_pdp:
            if v not in cols:
                cols.append(v)
        past_only_cols = [c for c in past_only_cols if c not in set(vars_for_pdp)]
    else:
        vars_for_pdp = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    if not vars_for_pdp:
        raise ValueError("No valid numeric covariates available for chronos_pdp.")

    h, n = int(horizon or estimator.prediction_length), len(df)
    if n <= h:
        raise InsufficientContextError(
            f"need more than horizon ({h}) rows to compute chronos_pdp, got {n}"
        )
    obs, ctx = df[target].to_numpy(dtype=np.float32), int(estimator.context_length)
    valid_anchors = [
        a
        for a in range(ctx if n >= ctx + h else max(1, (n - h) // 2), n - h + 1)
        if estimator._context_coverage(obs[max(0, a - ctx) : a]) >= estimator.min_context_coverage
    ]
    if not valid_anchors:
        raise InsufficientContextError(
            f"no anchor window has {100 * estimator.min_context_coverage:.0f}% observed context for chronos_pdp"
        )
    pick = np.unique(
        np.linspace(0, len(valid_anchors) - 1, min(int(n_anchors), len(valid_anchors)), dtype=int)
    )
    anchor_windows = [
        (
            obs[max(0, valid_anchors[int(i)] - ctx) : valid_anchors[int(i)]],
            df.iloc[max(0, valid_anchors[int(i)] - ctx) : valid_anchors[int(i)]],
            df.iloc[valid_anchors[int(i)] : valid_anchors[int(i)] + h],
        )
        for i in pick
    ]

    rows: list[dict[str, Any]] = []
    q_indices: tuple[int, int, int] | None = None
    for var in vars_for_pdp:
        grid = _numeric_grid(df[var], (q_lo, q_hi), int(grid_points))
        if grid is None or len(grid) == 0:
            continue
        items = [
            (hist, past, future.assign(**{var: float(gv)}))
            for gv in grid
            for hist, past, future in anchor_windows
        ]
        blocks = (
            estimator._forecast_blocks(items, cols, h, past_only_cols=past_only_cols)
            if past_only_cols
            else estimator._forecast_blocks(items, cols, h)
        )
        if q_indices is None:
            q_indices = _resolve_q_triple(estimator, quantiles)
        qi_lo, qi_mid, qi_hi = q_indices
        reshaped = blocks.reshape(len(grid), len(anchor_windows), blocks.shape[1], blocks.shape[2])
        for gi, gv in enumerate(grid):
            med = reshaped[gi, :, qi_mid, :]
            rows.append(
                {
                    "variable": var,
                    "value": float(gv),
                    "pdp_mean": float(np.nanmean(med)),
                    "pdp_std": float(np.nanstd(med)),
                    "pdp_lower": float(np.nanmean(reshaped[gi, :, qi_lo, :])),
                    "pdp_upper": float(np.nanmean(reshaped[gi, :, qi_hi, :])),
                }
            )
    return pd.DataFrame(
        rows, columns=["variable", "value", "pdp_mean", "pdp_std", "pdp_lower", "pdp_upper"]
    )


def chronos_impute(
    estimator: Any,
    df: pd.DataFrame,
    target: str,
    *,
    covariates: Sequence[str] | None = None,
    past_only_covariates: Sequence[str] | None = None,
    direction: str = "bidirectional",
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    max_gap: int | None = None,
    calibration: QuantileCalibration | CalibratedEstimator | None = None,
) -> pd.DataFrame:
    """Impute contiguous ``NaN`` gaps in ``target`` conditioned on meteorology."""
    if target not in df.columns:
        raise KeyError(f"target column absent from frame: {target!r}")
    if direction not in ("forward", "backward", "bidirectional"):
        raise ValueError(
            f"direction must be 'forward', 'backward', or 'bidirectional', got {direction!r}"
        )
    if max_gap is not None and int(max_gap) < 1:
        raise ValueError(f"max_gap must be >= 1, got {max_gap}")

    base, cal = _resolve_cal_and_base(estimator, calibration)
    base._check_index(df.index)
    cols = (
        list(covariates)
        if covariates is not None
        else base._resolve_covariates(df, target, exclude=past_only_covariates or ())
    )
    past_only_cols = base._resolve_past_only_covariates(df, target, cols, past_only_covariates)
    obs = df[target].to_numpy(dtype=float)
    n = len(obs)
    imputed, is_imputed, lower, upper = (
        obs.copy(),
        np.zeros(n, dtype=bool),
        np.full(n, np.nan),
        np.full(n, np.nan),
    )
    runs = [(s, e) for s, e in _find_nan_runs(obs) if max_gap is None or (e - s) <= int(max_gap)]

    if runs:
        ctx, step = int(base.context_length), int(base.prediction_length)
        q_indices: list[tuple[int, int, int]] = []

        def _roll_gap(
            frame: pd.DataFrame, target_arr: np.ndarray, s: int, e: int
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
            if s <= 0:
                return None
            ctx_start = max(0, s - ctx)
            init_hist = target_arr[ctx_start:s]
            if base._context_coverage(init_hist) < base.min_context_coverage:
                return None
            hist, past_df, med_l, lo_l, hi_l, cur = (
                init_hist.astype(np.float32, copy=True),
                frame.iloc[ctx_start:s],
                [],
                [],
                [],
                s,
            )
            while cur < e:
                nxt = min(cur + step, e)
                fut_df = frame.iloc[cur:nxt]
                blk = np.asarray(
                    base._forecast_block(hist, past_df, fut_df, cols, past_only_cols=past_only_cols)
                    if past_only_cols
                    else base._forecast_block(hist, past_df, fut_df, cols),
                    dtype=float,
                )
                if cal is not None:
                    blk = cal.rescale_block(blk, base._q_index)
                if not q_indices:
                    q_indices.append(_resolve_q_triple(base, quantiles))
                qi_lo, qi_mid, qi_hi = q_indices[0]
                med_c = np.asarray(blk[qi_mid], dtype=float)
                med_l.append(med_c)
                lo_l.append(np.asarray(blk[qi_lo], dtype=float))
                hi_l.append(np.asarray(blk[qi_hi], dtype=float))
                hist, past_df, cur = (
                    np.concatenate([hist, med_c.astype(np.float32)])[-ctx:],
                    pd.concat([past_df, fut_df]).iloc[-ctx:],
                    nxt,
                )
            return np.concatenate(med_l), np.concatenate(lo_l), np.concatenate(hi_l)

        use_fwd, use_bwd = (
            direction in ("forward", "bidirectional"),
            direction in ("backward", "bidirectional"),
        )
        rev_df, rev_obs = (
            (df.iloc[::-1].reset_index(drop=True), obs[::-1]) if use_bwd else (None, None)
        )
        for s, e in runs:
            length = e - s
            fwd = _roll_gap(df, obs, s, e) if use_fwd else None
            bwd_raw = (
                _roll_gap(rev_df, rev_obs, n - e, n - s)
                if (use_bwd and rev_df is not None and rev_obs is not None)
                else None
            )
            bwd = (
                (bwd_raw[0][::-1], bwd_raw[1][::-1], bwd_raw[2][::-1])
                if bwd_raw is not None
                else None
            )
            if fwd is not None and bwd is not None:
                k = np.arange(length, dtype=float)
                wf, wb = (length - k) / (length + 1.0), (k + 1.0) / (length + 1.0)
                med_f, lo_f, hi_f = (
                    wf * fwd[0] + wb * bwd[0],
                    wf * fwd[1] + wb * bwd[1],
                    wf * fwd[2] + wb * bwd[2],
                )
            elif fwd is not None:
                med_f, lo_f, hi_f = fwd
            elif bwd is not None:
                med_f, lo_f, hi_f = bwd
            else:
                log.warning(
                    "Skipping imputation of gap [%d:%d) (%d rows): insufficient observed context.",
                    s,
                    e,
                    length,
                )
                continue
            imputed[s:e], lower[s:e], upper[s:e], is_imputed[s:e] = med_f, lo_f, hi_f, True

    return pd.DataFrame(
        {
            "observed": obs,
            "imputed": imputed,
            "is_imputed": is_imputed,
            "lower": lower,
            "upper": upper,
        },
        index=df.index,
        columns=["observed", "imputed", "is_imputed", "lower", "upper"],
    )


class CovariateSensitivityCallback:
    """Trainer callback monitoring meteorological sensitivity during Chronos fine-tuning."""

    def __init__(
        self,
        df: pd.DataFrame,
        target: str,
        anchor: pd.Timestamp | str,
        *,
        horizon: int | None = None,
        met_features: Sequence[str] | None = None,
        context_length: int = 2048,
        prediction_length: int = 168,
        use_calendar: bool = True,
        past_only_covariates: Sequence[str] | None = None,
        eval_steps: int = 50,
        min_pct_shift: float = 1.0,
        patience: int = 1,
        stop_on_collapse: bool = False,
        random_state: int = 0,
    ) -> None:
        if int(eval_steps) < 1:
            raise ValueError(f"eval_steps must be >= 1, got {eval_steps}")
        if float(min_pct_shift) < 0.0:
            raise ValueError(f"min_pct_shift must be >= 0, got {min_pct_shift}")
        if int(patience) < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        if target not in df.columns:
            raise KeyError(f"target column absent from frame: {target!r}")
        self.df, self.target, self.anchor = df, target, pd.Timestamp(anchor)
        self.horizon, self.context_length, self.prediction_length = (
            int(horizon or prediction_length),
            int(context_length),
            int(prediction_length),
        )
        self.met_features = list(met_features) if met_features is not None else None
        self.use_calendar, self.past_only_covariates = (
            bool(use_calendar),
            list(past_only_covariates) if past_only_covariates is not None else None,
        )
        (
            self.eval_steps,
            self.min_pct_shift,
            self.patience,
            self.stop_on_collapse,
            self.random_state,
        ) = (
            int(eval_steps),
            float(min_pct_shift),
            int(patience),
            bool(stop_on_collapse),
            int(random_state),
        )
        self.history: list[dict[str, float]] = []
        self._below_count = 0

    def _evaluate_model(self, model: Any, step: int) -> dict[str, float]:
        probe = ChronosEstimator(
            context_length=self.context_length,
            prediction_length=self.prediction_length,
            met_covariates=self.met_features,
            use_calendar=self.use_calendar,
            device="cpu",
            past_only_covariates=self.past_only_covariates,
        )
        was_training = (
            bool(getattr(model, "training", False)) if not hasattr(model, "predict") else False
        )
        try:
            if hasattr(model, "predict"):
                probe._pipeline = model
                if hasattr(model, "quantiles"):
                    probe._quantiles = np.asarray(model.quantiles, dtype=float)
            else:
                from chronos.chronos2 import Chronos2Pipeline

                if hasattr(model, "eval"):
                    model.eval()
                probe._pipeline = Chronos2Pipeline(model=model)
                probe._quantiles = np.asarray(probe._pipeline.quantiles, dtype=float)
            shift = probe.covariate_sensitivity(
                self.df,
                self.target,
                self.anchor,
                horizon=self.horizon,
                met_features=self.met_features,
                random_state=self.random_state,
            )
        finally:
            if was_training and hasattr(model, "train"):
                model.train()
        entry: dict[str, float] = {"step": float(step), **{k: float(v) for k, v in shift.items()}}
        self.history.append(entry)
        return entry

    def on_step_end(
        self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any
    ) -> Any:
        step = int(getattr(state, "global_step", 0))
        if step <= 0 or step % self.eval_steps != 0 or model is None:
            return control
        pct = self._evaluate_model(model, step)["pct_of_prediction"]
        if pct < self.min_pct_shift:
            self._below_count += 1
            log.warning(
                "Chronos fine-tuning step %d: covariate sensitivity dropped to %.2f%% (threshold %.2f%%; streak %d/%d).",
                step,
                pct,
                self.min_pct_shift,
                self._below_count,
                self.patience,
            )
            if self.stop_on_collapse and self._below_count >= self.patience:
                control.should_training_stop = True
        else:
            self._below_count = 0
        return control

    def _noop(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return control

    on_init_end = on_train_begin = on_train_end = on_epoch_begin = on_epoch_end = _noop
    on_step_begin = on_pre_optimizer_step = on_optimizer_step = on_substep_end = _noop
    on_evaluate = on_predict = on_save = on_log = on_prediction_step = on_push_begin = _noop
