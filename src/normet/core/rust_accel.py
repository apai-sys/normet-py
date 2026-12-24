"""Optional Safe-Rust kernel loader and zero-copy tree-ensemble compiler.

Provides a single unified entry point for all Safe-Rust kernels built from
``rust/`` (``normet_rust``):

- Exact analytical tree interventional marginalisation (``exact_tree_normalise``,
  ``exact_tree_normalise_multi``, ``exact_tree_rolling``);
- Exact parallel Partial Dependence (``exact_tree_pdp_one``);
- Fast parallel flat-tree batch & resampled prediction (``batch_tree_predict``,
  ``batch_tree_predict_resampled``);
- Exact $O(n \\log n)$ Mann-Kendall $S$, prefix-sum parallel block bootstrap OLS,
  exact Euclidean kNN, and 1D RTS Kalman smoothing;
- Synthetic-control kernels whose dense products run on Apple Accelerate (the AMX
  matrix coprocessor on Apple Silicon; ``matrixmultiply`` elsewhere): the MC-NNM
  Soft-Impute loop (``mcnnm_core``), augmented-ridge LOO selection
  (``ridge_loo_augment``) and FISTA simplex weights (``simplex_weights_fista``);
- Batched (non-negative) ridge solves for the footprint inversions' CV,
  bootstrap and rolling windows (``ridge_batch``), and conformal inference's
  circular-shift / permutation statistics (``perm_stats``);
- Shorter-side Gram eigendecompositions (``gram_eigh``) that replace ASCM's
  per-fold SVDs.

Every function degrades cleanly to ``None`` when the compiled extension is
absent or when a model carries non-numeric/categorical splits, keeping the
pure-Python fallback 100% functional.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

_RUST_MOD: Any = None
_RUST_CHECKED: bool = False
_TREE_CACHE: dict[int, tuple[object, tuple[Any, ...], CompiledTreeEnsemble | None]] = {}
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
    #: Plain sums of leaf values in tree order, as the source model predicts (LightGBM
    #: gbdt/dart), so :func:`rust_tree_predict` may stand in for its ``predict``.
    bitwise_predict: bool = False
    #: The source model's own ``predict`` when the feature encoding is reproduced here
    #: rather than owned by the model (FLAML / scikit-learn LightGBM wrappers):
    #: :meth:`prepare_matrix` then checks a probe of rows against it on every call.
    reference_predict: Any = None
    sklearn_float32: bool = False

    def prepare_matrix(self, frame: pd.DataFrame) -> np.ndarray | None:
        """Extract contiguous float64 matrix matching the model's exact feature order & encoding."""
        cols = list(self.feature_names)
        if not all(c in frame.columns for c in cols):
            return None
        if self.prepare_fn is not None:
            try:
                arr = np.asarray(self.prepare_fn(frame), dtype=np.float64)
                if arr.ndim == 2 and arr.shape[1] == len(cols) and arr.shape[0] == len(frame):
                    arr = np.ascontiguousarray(arr, dtype=np.float64)
                    return arr if self._encoding_verified(frame, arr) else None
            except Exception:
                return None
            return None
        try:
            arr = frame[cols].to_numpy(dtype=np.float64, copy=True)
        except (TypeError, ValueError):
            return None
        if self.sklearn_float32:
            try:
                return self.kernel_input(arr)
            except ValueError:
                return None
        if self.native_nan:
            arr[np.isinf(arr)] = np.nan
        else:
            arr[~np.isfinite(arr)] = 0.0
        return np.ascontiguousarray(arr, dtype=np.float64)

    def kernel_input(self, values: np.ndarray) -> np.ndarray:
        """Mirror sklearn input rounding even for directly supplied arrays or PDP grids."""
        if self.sklearn_float32:
            with np.errstate(over="ignore"):
                values = np.asarray(values, dtype=np.float32)
            if np.isinf(values).any() or (not self.native_nan and np.isnan(values).any()):
                raise ValueError("Unsupported non-finite forest input")
        return np.ascontiguousarray(values, dtype=np.float64)

    def _encoding_verified(self, frame: pd.DataFrame, arr: np.ndarray) -> bool:
        """Probe rows predict bit for bit as ``reference_predict`` does (``True`` if unset)."""
        if self.reference_predict is None:
            return True
        rs = load_rust()
        if rs is None or len(arr) == 0:
            return rs is not None
        with_missing = np.flatnonzero(~np.isfinite(arr).all(axis=1))[:64]
        probe = np.unique(np.concatenate([np.arange(min(len(arr), 64)), with_missing]))
        got = np.asarray(
            rs.batch_tree_predict(
                self.left,
                self.right,
                self.feature,
                self.threshold,
                self.default_left,
                self.cat_mask,
                self.value,
                self.tree_roots,
                self.tree_ends,
                self.base_offset,
                np.ascontiguousarray(arr[probe]),
            ),
            dtype=float,
        )
        probe_df = frame.iloc[probe]
        try:
            want = np.asarray(self.reference_predict(probe_df), dtype=float).reshape(-1)
        except Exception:
            try:
                want = np.asarray(
                    self.reference_predict(probe_df[list(self.feature_names)]), dtype=float
                ).reshape(-1)
            except Exception:
                return False
        return bool(np.array_equal(got, want))


def _first_not_none(*values: Any) -> Any:
    """First argument that is not ``None`` (numpy arrays are never truth-tested)."""
    return next((v for v in values if v is not None), None)


def _lgb_pandas_encoder(
    feature_names: list[str], pandas_categorical: list[list[Any]] | None, preprocess: Any = None
) -> Any:
    """Frame -> float64 matrix the way LightGBM's ``predict`` converts a DataFrame.

    Categorical columns become codes over the training categories LightGBM stored
    (``pandas_categorical``), unseen levels NaN; other columns are cast to float64.
    ``preprocess`` (FLAML's own transform) runs first when given.
    """

    def prepare(frame: pd.DataFrame) -> np.ndarray:
        X = preprocess(frame) if preprocess is not None else frame
        X = X.reindex(columns=feature_names)
        cat_cols = [c for c in feature_names if isinstance(X[c].dtype, pd.CategoricalDtype)]
        levels = list(pandas_categorical or [])
        if len(cat_cols) != len(levels):
            raise ValueError("categorical columns do not match the booster's")
        cats = dict(zip(cat_cols, levels, strict=True))
        out = np.empty((len(X), len(feature_names)), dtype=np.float64)
        for j, c in enumerate(feature_names):
            col = X[c]
            if c in cats:
                if list(col.cat.categories) != list(cats[c]):
                    col = col.cat.set_categories(cats[c])
                codes = col.cat.codes.to_numpy().astype(np.float64)
                codes[codes < 0] = np.nan
                out[:, j] = codes
            else:
                out[:, j] = col.to_numpy(dtype=np.float64)
        return out

    return prepare


def _extract_lgb_booster(
    booster: Any,
    feature_names: list[str],
    *,
    native_nan: bool,
    prepare_fn: Any = None,
    reference_predict: Any = None,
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
    # Random-forest boosting averages its trees and linear trees fit a model per
    # leaf; the flat sum-of-leaf-values ensemble reproduces neither, so decline
    # (callers then use LightGBM's own predict).
    if dump.get("average_output") or int(dump.get("num_tree_per_iteration", 1) or 1) != 1:
        return None
    if any(
        "leaf_coeff" in str(ti.get("tree_structure", "")) or ti.get("is_linear") for ti in tree_info
    ):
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
            if mtype == "Zero":
                # zeros themselves follow the default branch, which ``<=`` cannot express
                return None
            if mtype == "None":
                # no missing value was seen in training: LightGBM reads one as 0.0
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
        bitwise_predict=True,
        reference_predict=reference_predict,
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
        if t.n_outputs != 1:
            return None
        missing_left = getattr(t, "missing_go_to_left", None)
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
                default_left.append(int(missing_left[i]) if missing_left is not None else 0)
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
        native_nan=all(hasattr(e.tree_, "missing_go_to_left") for e in flat_trees),
        sklearn_float32=True,
    )


def _extract_xgb_booster(
    booster: Any,
    feature_names: list[str],
    *,
    best_iteration: int | None = None,
    prepare_fn: Any = None,
    reference_predict: Any = None,
) -> CompiledTreeEnsemble | None:
    """Compile an XGBoost ``gbtree`` Booster into flat SoA arrays (numeric splits).

    XGBoost evaluates numerical splits in float32 with strict ``<`` (go left if
    ``float32(x) < float32(thr)``). Converting each float32 threshold to
    ``np.nextafter(np.float32(thr), np.float32(-np.inf))`` reproduces strict ``<``
    with the Safe-Rust kernel's ``<=`` test identically on all float32 inputs.
    """
    import json

    raw = json.loads(booster.save_raw(raw_format="json"))
    learner = raw.get("learner") or {}
    obj_name = str((learner.get("objective") or {}).get("name", ""))
    if obj_name not in (
        "reg:squarederror",
        "reg:absoluteerror",
        "reg:pseudohubererror",
        "reg:quantileerror",
    ):
        return None
    lmp = learner.get("learner_model_param") or {}
    if int(lmp.get("num_target", 1)) != 1 or int(lmp.get("num_class", 0)) not in (0, 1):
        return None
    gb = learner.get("gradient_booster") or {}
    if gb.get("name") != "gbtree":
        return None
    model_d = gb.get("model") or {}
    trees = model_d.get("trees") or []
    if not trees:
        return None
    best_it: Any = best_iteration
    if best_it is None:
        best_it = getattr(booster, "best_iteration", None)
    if best_it is None and hasattr(booster, "attributes"):
        attrs = booster.attributes() or {}
        best_it = attrs.get("best_iteration")
    if best_it is not None:
        n_par = max(1, int((model_d.get("gbtree_model_param") or {}).get("num_parallel_tree", 1)))
        trees = trees[: (int(best_it) + 1) * n_par]
        if not trees:
            return None

    bs_raw = str(lmp.get("base_score", "0.5")).strip()
    if bs_raw.startswith("[") and bs_raw.endswith("]"):
        bs_parts = [p.strip() for p in bs_raw[1:-1].split(",") if p.strip()]
        if len(bs_parts) != 1:
            return None
        base_score = float(np.float32(float(bs_parts[0])))
    else:
        base_score = float(np.float32(float(bs_raw)))

    left: list[int] = []
    right: list[int] = []
    feature: list[int] = []
    threshold: list[float] = []
    default_left: list[int] = []
    value: list[float] = []
    roots: list[int] = []
    ends: list[int] = []

    neg_inf = np.float32(-np.inf)
    for tr in trees:
        l_ch = tr.get("left_children") or []
        r_ch = tr.get("right_children") or []
        s_idx = tr.get("split_indices") or []
        s_cond = tr.get("split_conditions") or []
        d_left = tr.get("default_left") or []
        s_type = tr.get("split_type")
        if s_type is not None and any(int(st) != 0 for st in s_type):
            return None
        n_nodes = len(l_ch)
        if n_nodes == 0:
            return None
        off = len(left)
        roots.append(off)
        for i in range(n_nodes):
            li = int(l_ch[i])
            if li < 0:
                left.append(-1)
                right.append(-1)
                feature.append(0)
                threshold.append(0.0)
                default_left.append(0)
                value.append(float(np.float32(float(s_cond[i]))))
            else:
                left.append(off + li)
                right.append(off + int(r_ch[i]))
                feature.append(int(s_idx[i]))
                thr32 = np.float32(float(s_cond[i]))
                threshold.append(float(np.nextafter(thr32, neg_inf)))
                default_left.append(1 if int(d_left[i]) != 0 else 0)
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
        base_offset=base_score,
        feature_names=tuple(str(c) for c in feature_names),
        native_nan=True,
        prepare_fn=prepare_fn,
        reference_predict=reference_predict,
        sklearn_float32=True,
    )


def _fit_state(model: Any) -> tuple[Any, ...]:
    """The fitted parts of *model*, which ``fit`` or a further boosting round replaces.

    An estimator refitted in place is the same object with other trees, so identity
    alone does not say that a compiled copy is still current.
    """
    state: list[Any] = []
    inner = getattr(model, "model", None)
    for obj in (model, inner, getattr(inner, "estimator", None)):
        if obj is None:
            continue
        for name in ("_booster", "_Booster", "estimators_"):
            part = getattr(obj, name, None)
            state.append(part)
            state.append(len(part) if name == "estimators_" and part is not None else None)
        for booster in (obj, getattr(obj, "_booster", None), getattr(obj, "_Booster", None)):
            for name in ("num_trees", "num_boosted_rounds"):
                count = getattr(booster, name, None)
                state.append(count() if callable(count) else None)
            state.append(getattr(booster, "best_iteration", None))
        state.append(getattr(obj, "native_nan", None))
    return tuple(state)


def _same_state(a: tuple[Any, ...], b: tuple[Any, ...]) -> bool:
    return len(a) == len(b) and all(
        x is y or (isinstance(x, int) and isinstance(y, int) and x == y)
        for x, y in zip(a, b, strict=True)
    )


def extract_tree_ensemble(model: Any) -> CompiledTreeEnsemble | None:
    """Compile a supported tree model into flat Safe-Rust arrays (cached per fitted model)."""
    if model is None or isinstance(model, (str, bytes, int, float)):
        return None
    key = id(model)
    cached = _TREE_CACHE.get(key)
    try:
        state: tuple[Any, ...] | None = _fit_state(model)
    except Exception:
        state = None
    if (
        cached is not None
        and state is not None
        and cached[0] is model
        and _same_state(cached[1], state)
    ):
        return cached[2]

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
            # Explicit None checks: ``feature_names_in_`` is a numpy array, and
            # ``a or b`` on one raises, which used to make every FLAML model "unsupported".
            fnames = _first_not_none(
                getattr(model, "feature_names_in_", None),
                getattr(est, "feature_names_in_", None),
                est.feature_name() if hasattr(est, "feature_name") else None,
            )
            if fnames is not None:
                fnames_list = [str(c) for c in fnames]
                # LightGBM sklearn wrapper or raw Booster
                booster = _first_not_none(
                    getattr(est, "booster_", None),
                    est if type(est).__name__ == "Booster" else None,
                )
                if booster is not None and hasattr(booster, "dump_model"):
                    lgb_names = [str(c) for c in booster.feature_name()]
                    if set(lgb_names) <= set(fnames_list):
                        preprocess = (
                            getattr(model, "_preprocess", None) if inner is not None else None
                        )
                        compiled = _extract_lgb_booster(
                            booster,
                            lgb_names,
                            native_nan=True,
                            prepare_fn=_lgb_pandas_encoder(
                                lgb_names, booster.pandas_categorical, preprocess
                            ),
                            reference_predict=model.predict,
                        )
                elif type(est).__name__ in ("RandomForestRegressor", "ExtraTreesRegressor"):
                    n_est = len(getattr(est, "estimators_", []))
                    if n_est > 0:
                        compiled = _extract_sklearn_forest(
                            est, fnames_list, scale=1.0 / float(n_est)
                        )
                elif hasattr(est, "get_booster") or (
                    type(est).__name__ == "Booster" and hasattr(est, "save_raw")
                ):
                    xgb_booster = est.get_booster() if hasattr(est, "get_booster") else est
                    xgb_names = getattr(xgb_booster, "feature_names", None) or fnames_list
                    xgb_names_list = [str(c) for c in xgb_names]
                    preprocess = getattr(model, "_preprocess", None) if inner is not None else None
                    prep_fn = None
                    if preprocess is not None:

                        def _xgb_prep(
                            frame: pd.DataFrame,
                            _p: Any = preprocess,
                            _c: list[str] = xgb_names_list,
                        ) -> np.ndarray:
                            X_p = _p(frame)
                            return np.asarray(
                                X_p.reindex(columns=_c).to_numpy(dtype=np.float32),
                                dtype=np.float64,
                            )

                        prep_fn = _xgb_prep
                    best_it_est = _first_not_none(
                        getattr(est, "best_iteration", None),
                        getattr(xgb_booster, "best_iteration", None),
                    )
                    compiled = _extract_xgb_booster(
                        xgb_booster,
                        xgb_names_list,
                        best_iteration=int(best_it_est) if best_it_est is not None else None,
                        prepare_fn=prep_fn,
                    )
    except Exception:
        compiled = None

    if len(_TREE_CACHE) >= _TREE_CACHE_MAX:
        _TREE_CACHE.clear()
    if state is None:
        _TREE_CACHE.pop(key, None)
    else:
        _TREE_CACHE[key] = (model, state, compiled)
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
    if pool_weights is not None:
        w = np.asarray(pool_weights, dtype=float)
        if (
            w.shape != (len(w_pool),)
            or not np.isfinite(w).all()
            or (w < 0).any()
            or not np.isclose(w.sum(), 1.0, rtol=0.0, atol=1e-10)
        ):
            raise ValueError("pool_weights must be finite, nonnegative and sum to one")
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
            ens.kernel_input(x_fixed),
            ens.kernel_input(w_pool),
            np.ascontiguousarray(is_resampled, dtype=np.uint8),
            None if pool_weights is None else np.ascontiguousarray(pool_weights, dtype=np.float64),
        ),
        dtype=np.float64,
    )


def rust_exact_normalise_stratified(
    ens: CompiledTreeEnsemble,
    x_fixed: np.ndarray,
    w_pool: np.ndarray,
    is_resampled: np.ndarray,
    row_strata: np.ndarray,
    pool_strata: np.ndarray,
    n_strata: int,
) -> np.ndarray | None:
    fn = _kernel("exact_tree_normalise_stratified")
    if fn is None:
        return None
    return np.asarray(
        fn(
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
            ens.kernel_input(x_fixed),
            ens.kernel_input(w_pool),
            np.ascontiguousarray(is_resampled, dtype=np.uint8),
            np.ascontiguousarray(row_strata, dtype=np.int32),
            np.ascontiguousarray(pool_strata, dtype=np.int32),
            int(n_strata),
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
            ens.kernel_input(x_fixed),
            ens.kernel_input(w_pool),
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
            ens.kernel_input(x_fixed),
            ens.kernel_input(w_pool),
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
        ens.kernel_input(x_data),
        int(var_idx),
        ens.kernel_input(grid),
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
        ens.kernel_input(x_fixed),
        ens.kernel_input(w_pool),
        np.ascontiguousarray(is_resampled, dtype=np.uint8),
        np.ascontiguousarray(sample_indices, dtype=np.int64),
        int(back_transform_mode),
        float(smearing_factor),
    )
    return np.asarray(m, dtype=np.float64), np.asarray(s, dtype=np.float64)


def rust_batch_predict_resampled_matrix(
    ens: CompiledTreeEnsemble,
    x_fixed: np.ndarray,
    w_pool: np.ndarray,
    is_resampled: np.ndarray,
    sample_indices: np.ndarray,
    back_transform_mode: int = 0,
    smearing_factor: float = 1.0,
) -> np.ndarray | None:
    fn = _kernel("batch_tree_predict_resampled_matrix")
    if fn is None:
        return None
    out = fn(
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
        ens.kernel_input(x_fixed),
        ens.kernel_input(w_pool),
        np.ascontiguousarray(is_resampled, dtype=np.uint8),
        np.ascontiguousarray(sample_indices, dtype=np.int64),
        int(back_transform_mode),
        float(smearing_factor),
    )
    return np.asarray(out, dtype=np.float64)


def _kernel(name: str) -> Any | None:
    """Return ``normet_rust.<name>`` when the loaded extension provides it."""
    rs = load_rust()
    return getattr(rs, name, None) if rs is not None else None


def blas_backend() -> str | None:
    """Matrix-multiply backend of the compiled extension, or ``None`` without one."""
    fn = _kernel("blas_backend")
    return str(fn()) if fn is not None else None


def rust_ridge_loo_augment(
    Y: np.ndarray, U: np.ndarray, s: np.ndarray, g: np.ndarray, alphas: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Augmented-ridge LOO selection for every timestamp, or ``None`` to use numpy."""
    fn = _kernel("ridge_loo_augment")
    if fn is None:
        return None
    try:
        a_sel, m_treated, m_donors = fn(
            np.ascontiguousarray(Y, dtype=np.float64),
            np.ascontiguousarray(U, dtype=np.float64),
            np.ascontiguousarray(s, dtype=np.float64),
            np.ascontiguousarray(g, dtype=np.float64),
            np.ascontiguousarray(alphas, dtype=np.float64),
        )
    except ValueError:
        return None
    return np.asarray(a_sel), np.asarray(m_treated), np.asarray(m_donors)


def rust_mcnnm_core(
    Y_full: np.ndarray,
    M_obs: np.ndarray,
    lam: float,
    *,
    max_iter: int,
    tol: float,
    with_unit_fe: bool,
    with_time_fe: bool,
) -> tuple[np.ndarray, int, bool, float] | None:
    """Dense MC-NNM Soft-Impute loop on the Gram/AMX path, or ``None`` to use numpy.

    Returns ``(fitted, last_iter, converged, last_diff)``. The kernel declines
    (and this returns ``None``) when an observed cell is non-finite or ``lam``
    falls below ``1e-3 * sigma_max`` at some iteration, where forming the Gram
    matrix would cost more accuracy than LAPACK's SVD.
    """
    fn = _kernel("mcnnm_core")
    if fn is None:
        return None
    try:
        fitted, last_iter, converged, last_diff = fn(
            np.ascontiguousarray(Y_full, dtype=np.float64),
            np.ascontiguousarray(M_obs, dtype=bool),
            float(lam),
            int(max_iter),
            float(tol),
            bool(with_unit_fe),
            bool(with_time_fe),
        )
    except ValueError:
        return None
    return np.asarray(fitted), int(last_iter), bool(converged), float(last_diff)


def rust_simplex_weights(
    X: np.ndarray, y: np.ndarray, l2_penalty: float, max_iter: int, tol: float
) -> np.ndarray | None:
    """FISTA simplex least-squares weights, or ``None`` to use numpy."""
    fn = _kernel("simplex_weights_fista")
    if fn is None:
        return None
    try:
        w = fn(
            np.ascontiguousarray(X, dtype=np.float64),
            np.ascontiguousarray(y, dtype=np.float64).ravel(),
            float(l2_penalty),
            int(max_iter),
            float(tol),
        )
    except ValueError:
        return None
    return np.asarray(w, dtype=float)


def rust_ridge_batch(
    F: np.ndarray,
    y: np.ndarray,
    row_sets: list[np.ndarray],
    alphas: np.ndarray,
    *,
    non_negative: bool,
    center: bool,
    spatial_gram: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Batched (non-negative) ridge solves on row subsets, or ``None`` to use scipy.

    ``row_sets[k]`` holds the integer rows of task ``k`` (repeats allowed).
    Returns ``(betas (K, p), intercepts (K,), ok (K,))``; tasks with
    ``ok == False`` were declined (ill-conditioned or no convergence).
    """
    fn = _kernel("ridge_batch")
    if fn is None or not row_sets:
        return None
    offsets = np.zeros(len(row_sets) + 1, dtype=np.int64)
    np.cumsum([len(r) for r in row_sets], out=offsets[1:])
    rows = np.concatenate([np.asarray(r, dtype=np.int64).ravel() for r in row_sets])
    try:
        betas, intercepts, ok = fn(
            np.ascontiguousarray(F, dtype=np.float64),
            np.ascontiguousarray(y, dtype=np.float64).ravel(),
            rows,
            offsets,
            np.ascontiguousarray(alphas, dtype=np.float64).ravel(),
            bool(non_negative),
            bool(center),
            None if spatial_gram is None else np.ascontiguousarray(spatial_gram, dtype=np.float64),
        )
    except ValueError:
        return None
    return np.asarray(betas), np.asarray(intercepts), np.asarray(ok, dtype=bool)


def rust_perm_stats(
    u: np.ndarray,
    post_pos: np.ndarray,
    *,
    lp: bool,
    q: float,
    shifts: np.ndarray | None = None,
    idx: np.ndarray | Callable[[], np.ndarray] | None = None,
) -> np.ndarray | None:
    """Conformal permutation statistics, or ``None`` to use numpy.

    Pass ``shifts`` for circular shifts of the post window, or ``idx`` (an
    ``(R, n_post)`` index matrix, or a callable building it, so callers only pay
    for it when the kernel exists) for i.i.d. permutations.
    """
    fn = _kernel("perm_stats")
    if fn is None or (shifts is None) == (idx is None):
        return None
    try:
        if shifts is not None:
            out = fn(
                np.ascontiguousarray(u, dtype=np.float64),
                np.ascontiguousarray(post_pos, dtype=np.int64),
                bool(lp),
                float(q),
                shifts=np.ascontiguousarray(shifts, dtype=np.int64),
            )
        else:
            mat = idx() if callable(idx) else idx
            out = fn(
                np.ascontiguousarray(u, dtype=np.float64),
                np.ascontiguousarray(post_pos, dtype=np.int64),
                bool(lp),
                float(q),
                idx=np.ascontiguousarray(mat, dtype=np.int64),
            )
    except ValueError:
        return None
    return np.asarray(out, dtype=float)


def rust_gram_eigh(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool] | None:
    """Eigendecomposition of the shorter-side Gram matrix of ``x``, or ``None``.

    Returns ``(w, v, rows_side)``: ``x @ x.T`` when ``rows_side`` else
    ``x.T @ x``, eigenvalues ascending, eigenvectors in the columns of ``v``.
    """
    fn = _kernel("gram_eigh")
    if fn is None:
        return None
    try:
        w, v, rows_side = fn(np.ascontiguousarray(x, dtype=np.float64))
    except ValueError:
        return None
    return np.asarray(w), np.asarray(v), bool(rows_side)


def rust_tree_predict(
    model: Any,
    frame: pd.DataFrame,
    reference: Callable[[pd.DataFrame], np.ndarray],
) -> np.ndarray | None:
    """Predict with the Rust tree kernel where it gives the model's own bits, else ``None``.

    Only ensembles flagged ``bitwise_predict`` qualify, and without a model-side
    ``prepare_fn`` only frames with no categorical feature columns (their codes are
    the model's business). Each call first predicts a probe of rows (the first 128
    and up to 128 holding a missing value) both ways through ``reference`` (the
    model's normal predict) and declines on any difference.
    """
    rs = load_rust()
    ens = extract_tree_ensemble(model) if rs is not None else None
    if ens is None or not ens.bitwise_predict:
        return None
    cols = list(ens.feature_names)
    if ens.prepare_fn is None and any(
        isinstance(frame[c].dtype, pd.CategoricalDtype) for c in cols if c in frame.columns
    ):
        return None
    X = ens.prepare_matrix(frame)
    if X is None or len(X) != len(frame) or rs is None:
        return None
    kernel = rs.batch_tree_predict

    def _predict(rows: np.ndarray) -> np.ndarray:
        return np.asarray(
            kernel(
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
                np.ascontiguousarray(rows, dtype=np.float64),
            ),
            dtype=float,
        )

    with_missing = np.flatnonzero(~np.isfinite(X).all(axis=1))[:128]
    probe = np.unique(np.concatenate([np.arange(min(len(X), 128)), with_missing]))
    try:
        want = np.asarray(reference(frame.iloc[probe]), dtype=float).reshape(-1)
    except Exception:
        return None
    if not np.array_equal(_predict(X[probe]), want):
        return None
    return _predict(X)
