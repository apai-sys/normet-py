"""Feature introspection and block-permutation importance helpers."""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import pandas as pd

from ..utils._config import DEFAULT_SEED, resolve_workers
from ..utils.logging import get_logger

log = get_logger(__name__)
__all__ = ["extract_features", "model_feature_names", "permutation_importance"]


def _flaml_booster(model: Any) -> Any:
    est = getattr(model, "model", None)
    try:
        lgb_est = getattr(est, "estimator", est)
        return getattr(lgb_est, "booster_", None) or getattr(lgb_est, "booster", None)
    except Exception:
        return None


def _sort_by_importance(
    names: Sequence[Any], importances: Sequence[Any], ascending: bool
) -> list[str]:
    fn = [str(n) for n in names]
    clean: list[float] = []
    for raw in importances or ():
        try:
            v = float(raw)
            clean.append(v if np.isfinite(v) else 0.0)
        except Exception:
            clean.append(0.0)
    if not clean or len(set(clean)) <= 1:
        return fn
    order = sorted(range(len(fn)), key=lambda k: (clean[k], fn[k]), reverse=not ascending)
    return [fn[i] for i in order]


def model_feature_names(model: Any) -> list[str]:
    """Extract predictor column names in the model's exact training order."""
    from ..world_model.latent_wm import SeparableWorldModel

    if isinstance(model, SeparableWorldModel):
        if getattr(model, "_met_cols", None) is not None:
            return [str(c) for c in model._met_cols]
        raise AttributeError("SeparableWorldModel must be fitted before extracting features.")

    model_type = getattr(model, "backend", None)
    if model_type == "flaml":
        booster = _flaml_booster(model)
        if booster is not None:
            try:
                if names := list(map(str, booster.feature_name())):
                    return names
            except Exception:
                pass
        est = getattr(model, "model", None)
        for obj in (model, est, getattr(est, "estimator", None)):
            for attr in ("feature_names_in_", "feature_name_"):
                if (
                    obj is not None
                    and (vals := getattr(obj, attr, None)) is not None
                    and (names := list(map(str, list(vals))))
                ):
                    return names
        raise AttributeError("FLAML estimator does not expose feature names.")

    if model_type == "lightgbm":
        try:
            if names := list(map(str, model.feature_name())):
                return names
        except Exception as e:
            raise AttributeError("LightGBM model does not expose feature names.") from e
        raise AttributeError("LightGBM model does not expose feature names.")

    if (
        model_type in {"sklearn", "rf"}
        or hasattr(model, "feature_names_in_")
        or hasattr(model, "feature_name_")
    ):
        for attr in ("feature_names_in_", "feature_name_"):
            if (vals := getattr(model, attr, None)) is not None and (
                names := list(map(str, list(vals)))
            ):
                return names
        raise AttributeError("Model does not expose feature names.")

    raise TypeError(
        f"Unsupported model type '{model_type}'. Expected one of: 'flaml', 'lightgbm', 'sklearn'."
    )


def extract_features(model: Any, importance_ascending: bool = False) -> list[str]:
    """Extract and sort predictor feature names by model importance."""
    from ..world_model.latent_wm import SeparableWorldModel

    if isinstance(model, SeparableWorldModel):
        return model_feature_names(model)

    model_type = getattr(model, "backend", None)
    if model_type == "flaml":
        feature_names: list[str] | None = None
        importances: list[float] | None = None
        booster = _flaml_booster(model)
        if booster is not None:
            try:
                feature_names = list(map(str, booster.feature_name()))
                importances = list(booster.feature_importance(importance_type="gain"))
            except Exception as e:
                log.debug("LightGBM booster feature importance failed: %s", e)
                booster = None
        if booster is None:
            est = getattr(model, "model", None)
            for obj in (model, est, getattr(est, "estimator", None)):
                if obj is None:
                    continue
                fn = getattr(obj, "feature_name_", None)
                if fn is None:
                    fn = getattr(obj, "feature_names_in_", None)
                imp = getattr(obj, "feature_importances_", None)
                if fn is not None and imp is not None:
                    feature_names, importances = list(map(str, list(fn))), list(imp)
                    log.debug("Using sklearn-style feature importances.")
                    break
        if feature_names is None or importances is None:
            raise AttributeError("FLAML estimator does not expose feature names/importances.")
        return _sort_by_importance(feature_names, importances, importance_ascending)

    if model_type == "lightgbm":
        try:
            return _sort_by_importance(
                list(model.feature_name()),
                list(model.feature_importance(importance_type="gain")),
                importance_ascending,
            )
        except Exception as e:
            raise AttributeError("LightGBM model does not expose feature names/importances.") from e

    if model_type in {"sklearn", "rf"} or hasattr(model, "feature_names_in_"):
        try:
            fn = list(model.feature_names_in_)
        except Exception as e:
            log.debug("feature_names_in_ unavailable; falling back to feature_name_: %s", e)
            fn = list(getattr(model, "feature_name_", [])) or list(
                getattr(model, "feature_names_in_", [])
            )
        try:
            imps = list(model.feature_importances_)
        except Exception as e:
            log.debug("feature_importances_ unavailable; using insertion order: %s", e)
            imps = []
        if not fn:
            raise AttributeError("Model does not expose feature names.")
        return _sort_by_importance(fn, imps, importance_ascending)

    raise TypeError(
        f"Unsupported model type '{model_type}'. Expected one of: 'flaml', 'lightgbm', 'sklearn'."
    )


def _eval_metric_score(y_pred: np.ndarray, y_true: np.ndarray, metric_key: str) -> float:
    mask = np.isfinite(y_pred) & np.isfinite(y_true)
    if not np.any(mask):
        return float("nan")
    yp, yt = y_pred[mask], y_true[mask]
    if metric_key == "RMSE":
        return float(np.sqrt(np.mean((yp - yt) ** 2)))
    if metric_key in ("MGE", "MAE"):
        return float(np.mean(np.abs(yp - yt)))
    if metric_key == "NSE":
        sst = float(np.sum((yt - np.mean(yt)) ** 2))
        return float(1.0 - np.sum((yp - yt) ** 2) / sst) if sst > 1e-12 else float("nan")
    if float(np.std(yp)) <= 1e-12 or float(np.std(yt)) <= 1e-12:
        return float("nan")
    r = float(np.corrcoef(yp, yt)[0, 1])
    return float(r * r)


def _invert_log(
    yhat: np.ndarray, log_transform: bool, back_transform: str, sf: float
) -> np.ndarray:
    if not log_transform:
        return yhat
    return (
        np.clip(sf * np.exp(yhat) - 1.0, 0.0, None)
        if back_transform == "smearing"
        else np.clip(np.expm1(yhat), 0.0, None)
    )


def permutation_importance(
    df: pd.DataFrame,
    model: object,
    *,
    target: str = "value",
    covariates: Sequence[str] | None = None,
    subset: str | None = "testing",
    metric: str = "RMSE",
    n_repeats: int = 10,
    block_size: int = 1,
    log_transform: bool = False,
    back_transform: str = "arithmetic",
    smearing_factor: float = 1.0,
    seed: int = DEFAULT_SEED,
    n_cores: int | None = None,
) -> pd.DataFrame:
    """Out-of-sample (optionally block-permuted) permutation feature importance."""
    from ..model.predict import ml_predict
    from ..world_model.latent_wm import SeparableWorldModel

    metric_key = str(metric).strip().upper()
    if metric_key not in {"RMSE", "MGE", "MAE", "NSE", "R2"}:
        raise ValueError(
            f"Unsupported `metric` {metric!r}; choose from ('RMSE', 'MGE', 'MAE', 'NSE', 'R2')."
        )
    checks: tuple[tuple[str, object], ...] = (("n_repeats", n_repeats), ("block_size", block_size))
    for name, val in checks:
        if isinstance(val, bool) or not isinstance(val, numbers.Integral) or int(val) < 1:
            raise ValueError(f"`{name}` must be >= 1, got {val!r}.")
    if back_transform not in ("arithmetic", "smearing", "geometric"):
        raise ValueError(
            f"`back_transform` must be 'arithmetic', 'smearing', or 'geometric', got {back_transform!r}."
        )
    sf = float(smearing_factor)
    if not np.isfinite(sf) or sf <= 0.0:
        raise ValueError(
            f"`smearing_factor` must be a positive finite float, got {smearing_factor!r}."
        )
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in DataFrame.")

    eval_vars = [
        c
        for c in (
            [str(c) for c in covariates] if covariates is not None else model_feature_names(model)
        )
        if c in df.columns
    ]
    if not eval_vars:
        raise ValueError("No evaluation covariates found in `df`.")

    work = df
    if (
        "set" in work.columns
        and subset not in (None, "all")
        and not (sub_df := work.loc[work["set"] == subset]).empty
    ):
        work = sub_df
    work = work.copy()
    if "date" not in work.columns and isinstance(work.index, pd.DatetimeIndex):
        work["date"] = work.index
    if "date" in work.columns and pd.api.types.is_datetime64_any_dtype(work["date"]):
        work = work.sort_values("date", kind="stable")
    work = work.reset_index(drop=True)

    y_raw = pd.to_numeric(work[target], errors="coerce").to_numpy(dtype=float)
    y_true = np.expm1(y_raw) if log_transform else y_raw
    n_cores_eff = resolve_workers(n_cores)

    is_world_model = isinstance(model, SeparableWorldModel)
    wm_model: SeparableWorldModel | None = None
    wm_cal: np.ndarray | None = None
    wm_base_lat: np.ndarray | None = None
    wm_species_idx = 0
    if is_world_model:
        from ..world_model._common import _ensure_datetime_frame

        wm = wm_model = cast(SeparableWorldModel, model)
        observed_met = wm._met_observed(work)
        work, y_true = work.loc[observed_met].reset_index(drop=True), y_true[observed_met]
        if work.empty:
            raise ValueError(f"no row has all of the model's met columns {wm._met_cols} observed.")
        wm_frame = _ensure_datetime_frame(work)
        wm_cal = wm._calendar_basis(pd.DatetimeIndex(wm_frame.index))
        X_met0, X_met_raw0 = wm._build_met_features(wm_frame, fit_state=False)
        wm_base_lat, wm_met_lat0 = wm._predict_latent_components(wm_cal, X_met0, X_met_raw0)
        if target in wm._species:
            wm_species_idx = list(wm._species).index(target)
        base_pred = np.asarray(
            wm.decode(wm_base_lat + wm_met_lat0)[:, wm_species_idx], dtype=float
        ).reshape(-1)
    else:
        base_pred = _invert_log(
            np.asarray(ml_predict(model, work, num_threads=n_cores_eff), dtype=float),
            log_transform,
            back_transform,
            sf,
        )

    base_score = _eval_metric_score(base_pred, y_true, metric_key)
    higher_is_better = metric_key in ("NSE", "R2")
    n, b_len, repeats = len(work), int(block_size), int(n_repeats)
    rng = np.random.default_rng(seed)
    blocks = [np.arange(s, min(n, s + b_len)) for s in range(0, n, b_len)] if b_len > 1 else []
    per_block = max(1, 1_000_000 // max(n, 1))
    X_perm = work.copy()
    rows: list[dict[str, Any]] = []

    for col in eval_vars:
        diffs: list[float] = []
        col_vals = work[col].to_numpy()
        for start in range(0, repeats, per_block):
            n_blk = min(per_block, repeats - start)
            X_stack = pd.concat([X_perm] * n_blk, ignore_index=True)
            perm_idx = np.empty(n_blk * n, dtype=np.intp)
            for j in range(n_blk):
                perm_idx[j * n : (j + 1) * n] = (
                    rng.permutation(n)
                    if (b_len == 1 or len(blocks) <= 1)
                    else np.concatenate([blocks[k] for k in rng.permutation(len(blocks))])
                )
            X_stack[col] = col_vals[perm_idx]
            y_stack: np.ndarray
            if is_world_model:
                assert wm_model is not None and wm_cal is not None and wm_base_lat is not None
                X_met_b, X_met_raw_b = wm_model._build_met_features(
                    X_stack,
                    fit_state=False,
                    tau=(
                        np.tile(wm_model._frame_phase(wm_frame), n_blk)
                        if getattr(wm_model, "_season_on", False)
                        else None
                    ),
                )
                cal_b = np.tile(wm_cal, (n_blk, 1)) if wm_cal.ndim == 2 else np.tile(wm_cal, n_blk)
                base_b = (
                    np.tile(wm_base_lat, (n_blk, 1))
                    if wm_base_lat.ndim == 2
                    else np.tile(wm_base_lat, n_blk)
                )
                _, met_b = wm_model._predict_latent_components(cal_b, X_met_b, X_met_raw_b)
                y_stack = np.asarray(
                    wm_model.decode(base_b + met_b)[:, wm_species_idx], dtype=float
                ).reshape(-1)
            else:
                y_stack = _invert_log(
                    np.asarray(ml_predict(model, X_stack, num_threads=n_cores_eff), dtype=float),
                    log_transform,
                    back_transform,
                    sf,
                )
            for j in range(n_blk):
                perm_score = _eval_metric_score(y_stack[j * n : (j + 1) * n], y_true, metric_key)
                diffs.append(
                    float(
                        (base_score - perm_score) if higher_is_better else (perm_score - base_score)
                    )
                )
        arr_d = np.asarray(diffs, dtype=float)
        rows.append(
            {
                "variable": col,
                "importance_mean": float(np.nanmean(arr_d)),
                "importance_std": float(np.nanstd(arr_d, ddof=1)) if repeats > 1 else 0.0,
                "baseline_score": float(base_score),
                "metric": metric,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("importance_mean", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )
