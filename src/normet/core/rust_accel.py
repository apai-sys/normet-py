"""Optional Safe-Rust kernel loader and zero-copy tree-ensemble compiler.

Provides a single unified entry point for all Safe-Rust kernels built from
``rust/`` (``normet_rust``):

- Exact analytical tree interventional marginalisation (``exact_tree_normalise``,
  ``exact_tree_normalise_multi``, ``exact_tree_rolling``);
- Exact parallel Partial Dependence (``exact_tree_pdp_one``);
- Fast parallel flat-tree batch & resampled prediction (``batch_tree_predict``,
  ``batch_tree_predict_resampled``);
- Exact $O(n \\log n)$ Mann-Kendall $S$, prefix-sum parallel block bootstrap OLS,
  exact Euclidean kNN, and 1D RTS Kalman smoothing.

Every function degrades cleanly to ``None`` when the compiled extension is
absent or when a model carries non-numeric/categorical splits, keeping the
pure-Python fallback 100% functional.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

_RUST_MOD: Any = None
_RUST_CHECKED: bool = False
_TREE_CACHE: dict[int, tuple[object, CompiledTreeEnsemble | None]] = {}
_TREE_CACHE_MAX = 32


def load_rust() -> Any | None:
    """Return the compiled ``normet_rust`` module if available, else ``None``."""
    global _RUST_MOD, _RUST_CHECKED
    if _RUST_CHECKED:
        return _RUST_MOD
    _RUST_CHECKED = True
    for mod_name in ("normet.normet_rust", "normet_rust"):
        try:
            mod = __import__(mod_name, fromlist=["exact_tree_normalise"])
            if hasattr(mod, "exact_tree_normalise"):
                _RUST_MOD = mod
                return _RUST_MOD
        except Exception:
            continue
    return None


@dataclass(frozen=True)
class CompiledTreeEnsemble:
    """Flat contiguous SoA representation of an additive tree ensemble."""

    left: np.ndarray  # int32
    right: np.ndarray  # int32
    feature: np.ndarray  # int32
    threshold: np.ndarray  # float64
    default_left: np.ndarray  # uint8
    cat_mask: np.ndarray  # uint64 (0 = numeric <=, non-zero = categorical bitset over 0..63)
    value: np.ndarray  # float64
    tree_roots: np.ndarray  # int64
    tree_ends: np.ndarray  # int64
    base_offset: float
    feature_names: tuple[str, ...]
    native_nan: bool = False
    prepare_fn: Any = None

    def prepare_matrix(self, frame: pd.DataFrame) -> np.ndarray | None:
        """Extract contiguous float64 matrix matching the model's exact feature order & encoding."""
        cols = list(self.feature_names)
        if not all(c in frame.columns for c in cols):
            return None
        if self.prepare_fn is not None:
            try:
                arr = np.asarray(self.prepare_fn(frame), dtype=np.float64)
                if arr.ndim == 2 and arr.shape[1] == len(cols):
                    return np.ascontiguousarray(arr, dtype=np.float64)
            except Exception:
                return None
        try:
            arr = frame[cols].to_numpy(dtype=np.float64, copy=True)
        except (TypeError, ValueError):
            return None
        if self.native_nan:
            arr[np.isinf(arr)] = np.nan
        else:
            arr[~np.isfinite(arr)] = 0.0
        return np.ascontiguousarray(arr, dtype=np.float64)


def _extract_lgb_booster(
    booster: Any,
    feature_names: list[str],
    *,
    native_nan: bool,
    prepare_fn: Any = None,
) -> CompiledTreeEnsemble | None:
    """Compile a LightGBM Booster into flat SoA arrays (numeric & <=64-level categorical splits)."""
    dump = booster.dump_model()
    if str(dump.get("objective", "regression")).split()[0] not in (
        "regression",
        "regression_l1",
        "huber",
        "fair",
        "quantile",
        "mape",
    ):
        return None
    tree_info = dump.get("tree_info") or []
    if not tree_info:
        return None

    left: list[int] = []
    right: list[int] = []
    feature: list[int] = []
    threshold: list[float] = []
    default_left: list[int] = []
    cat_mask: list[int] = []
    value: list[float] = []
    roots: list[int] = []
    ends: list[int] = []

    def _visit(node: dict[str, Any]) -> int | None:
        idx = len(left)
        if "leaf_value" in node:
            left.append(-1)
            right.append(-1)
            feature.append(0)
            threshold.append(0.0)
            default_left.append(0)
            cat_mask.append(0)
            value.append(float(node["leaf_value"]))
            return idx
        dec = str(node.get("decision_type", "<="))
        if dec == "<=":
            thr_f = float(node["threshold"])
            cm = 0
            mtype = str(node.get("missing_type", "None"))
            if mtype not in ("None", "NaN") and native_nan:
                def_l = 1 if thr_f >= 0.0 else 0
            else:
                def_l = 1 if bool(node.get("default_left", True)) else 0
        elif dec == "==":
            raw_thr = str(node["threshold"])
            cm = 0
            for tok in raw_thr.split("||"):
                tok = tok.strip()
                if not tok:
                    continue
                code = int(tok)
                if code < 0 or code >= 64:
                    return None
                cm |= 1 << code
            if cm == 0:
                return None
            thr_f = 0.0
            def_l = 1 if bool(node.get("default_left", False)) else 0
        else:
            return None
        left.append(0)
        right.append(0)
        feature.append(int(node["split_feature"]))
        threshold.append(thr_f)
        default_left.append(def_l)
        cat_mask.append(cm)
        value.append(0.0)
        cl = _visit(node["left_child"])
        if cl is None:
            return None
        cr = _visit(node["right_child"])
        if cr is None:
            return None
        left[idx] = cl
        right[idx] = cr
        return idx

    for ti in tree_info:
        r = len(left)
        if _visit(ti["tree_structure"]) is None:
            return None
        roots.append(r)
        ends.append(len(left))

    return CompiledTreeEnsemble(
        left=np.asarray(left, dtype=np.int32),
        right=np.asarray(right, dtype=np.int32),
        feature=np.asarray(feature, dtype=np.int32),
        threshold=np.asarray(threshold, dtype=np.float64),
        default_left=np.asarray(default_left, dtype=np.uint8),
        cat_mask=np.asarray(cat_mask, dtype=np.uint64),
        value=np.asarray(value, dtype=np.float64),
        tree_roots=np.asarray(roots, dtype=np.int64),
        tree_ends=np.asarray(ends, dtype=np.int64),
        base_offset=0.0,
        feature_names=tuple(str(c) for c in feature_names),
        native_nan=native_nan,
        prepare_fn=prepare_fn,
    )


def _extract_sklearn_forest(
    estimator: Any, feature_names: list[str], *, scale: float, base_offset: float = 0.0
) -> CompiledTreeEnsemble | None:
    """Compile sklearn RandomForestRegressor / ExtraTreesRegressor / GBR."""
    estimators = getattr(estimator, "estimators_", None)
    if estimators is None or len(estimators) == 0:
        return None
    flat_trees = [e[0] if isinstance(e, (list, tuple, np.ndarray)) else e for e in estimators]
    left: list[int] = []
    right: list[int] = []
    feature: list[int] = []
    threshold: list[float] = []
    default_left: list[int] = []
    value: list[float] = []
    roots: list[int] = []
    ends: list[int] = []

    for est in flat_trees:
        t = getattr(est, "tree_", None)
        if t is None:
            return None
        off = len(left)
        roots.append(off)
        n_nodes = int(t.node_count)
        cl = t.children_left
        cr = t.children_right
        feat = t.feature
        thr = t.threshold
        val = t.value.reshape(n_nodes, -1)[:, 0]
        for i in range(n_nodes):
            if cl[i] < 0:
                left.append(-1)
                right.append(-1)
                feature.append(0)
                threshold.append(0.0)
                default_left.append(0)
                value.append(float(val[i]) * scale)
            else:
                left.append(off + int(cl[i]))
                right.append(off + int(cr[i]))
                feature.append(int(feat[i]))
                threshold.append(float(thr[i]))
                default_left.append(1)
                value.append(0.0)
        ends.append(len(left))

    return CompiledTreeEnsemble(
        left=np.asarray(left, dtype=np.int32),
        right=np.asarray(right, dtype=np.int32),
        feature=np.asarray(feature, dtype=np.int32),
        threshold=np.asarray(threshold, dtype=np.float64),
        default_left=np.asarray(default_left, dtype=np.uint8),
        cat_mask=np.zeros(len(left), dtype=np.uint64),
        value=np.asarray(value, dtype=np.float64),
        tree_roots=np.asarray(roots, dtype=np.int64),
        tree_ends=np.asarray(ends, dtype=np.int64),
        base_offset=float(base_offset),
        feature_names=tuple(str(c) for c in feature_names),
        native_nan=False,
    )


def extract_tree_ensemble(model: Any) -> CompiledTreeEnsemble | None:
    """Compile a supported tree model into flat Safe-Rust arrays (cached per model)."""
    if model is None or isinstance(model, (str, bytes, int, float)):
        return None
    key = id(model)
    cached = _TREE_CACHE.get(key)
    if cached is not None and cached[0] is model:
        return cached[1]

    compiled: CompiledTreeEnsemble | None = None
    try:
        # 1. normet LgbModel
        if hasattr(model, "_booster") and hasattr(model, "feature_names"):
            compiled = _extract_lgb_booster(
                model._booster,
                list(model.feature_names),
                native_nan=bool(getattr(model, "native_nan", False)),
                prepare_fn=getattr(model, "_prepare_array", None),
            )
        else:
            # Unwrap FLAML AutoML -> inner estimator
            inner = getattr(model, "model", None)
            est = getattr(inner, "estimator", inner) if inner is not None else model
            fnames = (
                getattr(model, "feature_names_in_", None)
                or getattr(est, "feature_names_in_", None)
                or (est.feature_name() if hasattr(est, "feature_name") else None)
            )
            if fnames is not None:
                fnames_list = [str(c) for c in fnames]
                # LightGBM sklearn wrapper or raw Booster
                booster = getattr(est, "booster_", None) or (
                    est if type(est).__name__ == "Booster" else None
                )
                if booster is not None and hasattr(booster, "dump_model"):
                    compiled = _extract_lgb_booster(booster, fnames_list, native_nan=True)
                elif type(est).__name__ in ("RandomForestRegressor", "ExtraTreesRegressor"):
                    n_est = len(getattr(est, "estimators_", []))
                    if n_est > 0:
                        compiled = _extract_sklearn_forest(
                            est, fnames_list, scale=1.0 / float(n_est)
                        )
    except Exception:
        compiled = None

    if len(_TREE_CACHE) >= _TREE_CACHE_MAX:
        _TREE_CACHE.clear()
    _TREE_CACHE[key] = (model, compiled)
    return compiled


def rust_exact_normalise(
    ens: CompiledTreeEnsemble,
    x_fixed: np.ndarray,
    w_pool: np.ndarray,
    is_resampled: np.ndarray,
    pool_weights: np.ndarray | None = None,
) -> np.ndarray | None:
    rs = load_rust()
    if rs is None:
        return None
    return np.asarray(
        rs.exact_tree_normalise(
            ens.left,
            ens.right,
            ens.feature,
            ens.threshold,
            ens.default_left,
            ens.cat_mask,
            ens.value,
            ens.tree_roots,
            ens.tree_ends,
            ens.base_offset,
            np.ascontiguousarray(x_fixed, dtype=np.float64),
            np.ascontiguousarray(w_pool, dtype=np.float64),
            np.ascontiguousarray(is_resampled, dtype=np.uint8),
            None if pool_weights is None else np.ascontiguousarray(pool_weights, dtype=np.float64),
        ),
        dtype=np.float64,
    )


def rust_exact_normalise_multi(
    ens: CompiledTreeEnsemble,
    x_fixed: np.ndarray,
    w_pool: np.ndarray,
    masks: np.ndarray,
) -> np.ndarray | None:
    rs = load_rust()
    if rs is None:
        return None
    flat = np.asarray(
        rs.exact_tree_normalise_multi(
            ens.left,
            ens.right,
            ens.feature,
            ens.threshold,
            ens.default_left,
            ens.cat_mask,
            ens.value,
            ens.tree_roots,
            ens.tree_ends,
            ens.base_offset,
            np.ascontiguousarray(x_fixed, dtype=np.float64),
            np.ascontiguousarray(w_pool, dtype=np.float64),
            np.ascontiguousarray(masks, dtype=np.uint8),
        ),
        dtype=np.float64,
    )
    return flat.reshape(len(masks), len(x_fixed))


def rust_exact_rolling(
    ens: CompiledTreeEnsemble,
    x_fixed: np.ndarray,
    w_pool: np.ndarray,
    is_resampled: np.ndarray,
    win_starts: np.ndarray,
    win_ends: np.ndarray,
) -> np.ndarray | None:
    rs = load_rust()
    if rs is None:
        return None
    flat = np.asarray(
        rs.exact_tree_rolling(
            ens.left,
            ens.right,
            ens.feature,
            ens.threshold,
            ens.default_left,
            ens.cat_mask,
            ens.value,
            ens.tree_roots,
            ens.tree_ends,
            ens.base_offset,
            np.ascontiguousarray(x_fixed, dtype=np.float64),
            np.ascontiguousarray(w_pool, dtype=np.float64),
            np.ascontiguousarray(is_resampled, dtype=np.uint8),
            np.ascontiguousarray(win_starts, dtype=np.int64),
            np.ascontiguousarray(win_ends, dtype=np.int64),
        ),
        dtype=np.float64,
    )
    return flat.reshape(len(x_fixed), len(win_starts))


def rust_exact_pdp_one(
    ens: CompiledTreeEnsemble,
    x_data: np.ndarray,
    var_idx: int,
    grid: np.ndarray,
    back_transform_mode: int = 0,
    smearing_factor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    rs = load_rust()
    if rs is None:
        return None
    m, s = rs.exact_tree_pdp_one(
        ens.left,
        ens.right,
        ens.feature,
        ens.threshold,
        ens.default_left,
        ens.cat_mask,
        ens.value,
        ens.tree_roots,
        ens.tree_ends,
        ens.base_offset,
        np.ascontiguousarray(x_data, dtype=np.float64),
        int(var_idx),
        np.ascontiguousarray(grid, dtype=np.float64),
        int(back_transform_mode),
        float(smearing_factor),
    )
    return np.asarray(m, dtype=np.float64), np.asarray(s, dtype=np.float64)


def rust_batch_predict_resampled(
    ens: CompiledTreeEnsemble,
    x_fixed: np.ndarray,
    w_pool: np.ndarray,
    is_resampled: np.ndarray,
    sample_indices: np.ndarray,
    back_transform_mode: int = 0,
    smearing_factor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    rs = load_rust()
    if rs is None:
        return None
    m, s = rs.batch_tree_predict_resampled(
        ens.left,
        ens.right,
        ens.feature,
        ens.threshold,
        ens.default_left,
        ens.cat_mask,
        ens.value,
        ens.tree_roots,
        ens.tree_ends,
        ens.base_offset,
        np.ascontiguousarray(x_fixed, dtype=np.float64),
        np.ascontiguousarray(w_pool, dtype=np.float64),
        np.ascontiguousarray(is_resampled, dtype=np.uint8),
        np.ascontiguousarray(sample_indices, dtype=np.int64),
        int(back_transform_mode),
        float(smearing_factor),
    )
    return np.asarray(m, dtype=np.float64), np.asarray(s, dtype=np.float64)
