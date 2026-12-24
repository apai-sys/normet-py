"""LightGBM backend: cross-validated hyperparameter search, persistence, and :class:`LgbModel`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..utils import progress
from ..utils._config import DEFAULT_SEED
from ..utils._lazy import require
from ..utils._omp import tree_threads
from ..utils.logging import get_logger
from ._shared import (
    auto_train_threads,
    configure_openmp_passive_wait,
    prepare_training_frame,
    resolve_model_file,
    resolve_sample_weight,
    save_joblib_model,
)

log = get_logger(__name__)

__all__ = ["train_lgb", "save_lgb", "load_lgb", "LgbModel"]

_DEFAULT_CONFIG: dict[str, Any] = {
    "n_trials": 50,
    "cv_folds": 5,
    "cv_strategy": "auto",
    "cv_embargo": None,
    "nrounds": 1000,
    "early_stopping_rounds": 20,
    "learning_rate_min": 0.01,
    "learning_rate_max": 0.3,
    "objective": "regression",
    "metric": None,
    "alpha": None,
    "tweedie_variance_power": None,
    "deterministic": False,
}
_KNOWN_CONFIG_KEYS: frozenset[str] = frozenset(
    set(_DEFAULT_CONFIG)
    | {
        "num_leaves_min",
        "num_leaves_max",
        "native_nan",
        "n_estimators",
        "monotone_constraints",
        "interaction_constraints",
        "max_depth",
    }
)
_OBJECTIVE_DEFAULT_METRIC: dict[str, str] = {
    "regression": "rmse",
    "l2": "rmse",
    "l1": "l1",
    "mae": "l1",
    "huber": "huber",
    "fair": "fair",
    "tweedie": "tweedie",
    "poisson": "poisson",
    "quantile": "quantile",
}
_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "rmse": ("rmse", "l2"),
    "l2": ("l2", "rmse"),
    "l1": ("l1", "mae"),
    "mae": ("l1", "mae"),
    "huber": ("huber",),
    "fair": ("fair",),
    "tweedie": ("tweedie",),
    "poisson": ("poisson",),
    "quantile": ("quantile",),
}


def _is_categorical_series(s: pd.Series) -> bool:
    """True when a covariate needs LightGBM's categorical encoding."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        return True
    if not (pd.api.types.is_object_dtype(s.dtype) or pd.api.types.is_string_dtype(s.dtype)):
        return False
    non_na = s.dropna()
    return not non_na.empty and bool(pd.to_numeric(non_na, errors="coerce").isna().any())


def _sanitize_array(arr: np.ndarray, native_nan: bool) -> np.ndarray:
    mask = np.isinf(arr) if native_nan else ~np.isfinite(arr)
    if np.any(mask):
        arr = arr.copy()
        arr[mask] = np.nan if native_nan else 0.0
    return arr


def _encode_frame_for_lgb(
    X: pd.DataFrame,
    feature_names: list[str],
    category_levels: Mapping[str, list[Any]],
    *,
    native_nan: bool = False,
) -> np.ndarray:
    """Convert feature DataFrame to float64 matrix, honouring ``native_nan`` on numeric columns."""
    cols: list[np.ndarray] = []
    for col in feature_names:
        s, levels = X[col], category_levels.get(col)
        if levels is not None:
            level_map = {lvl: float(i) for i, lvl in enumerate(levels)}
            arr = (
                pd.Series(s, copy=False)
                .astype(object)
                .map(level_map)
                .to_numpy(dtype=float, na_value=np.nan)
            )
            if levels and not np.isfinite(arr).all():
                need = (~np.isfinite(arr)) & s.notna().to_numpy()
                if np.any(need):
                    str_map = {str(lvl): float(i) for i, lvl in enumerate(levels)}
                    sub = s.iloc[need] if hasattr(s, "iloc") else s[need]
                    arr = arr.copy()
                    arr[need] = (
                        pd.Series(sub, copy=False)
                        .astype(str)
                        .map(str_map)
                        .to_numpy(dtype=float, na_value=np.nan)
                    )
        else:
            arr = _sanitize_array(
                pd.to_numeric(s, errors="coerce").to_numpy(dtype=float), native_nan=native_nan
            )
        cols.append(arr)
    return np.column_stack(cols) if cols else np.empty((len(X), 0), dtype=float)


def _import_lightgbm() -> Any:
    """Dynamically import lightgbm."""
    configure_openmp_passive_wait()
    return require("lightgbm", hint="pip install lightgbm")


def _infer_num_leaves_range(n: int, cfg: dict[str, Any]) -> tuple[int, int]:
    """Compute [min, max] num_leaves from dataset size and user config."""
    lo = cfg.get("num_leaves_min")
    hi = cfg.get("num_leaves_max")
    lo = max(8, min(127, n // 20)) if lo is None else lo
    hi = min(127, max(16, n // 3)) if hi is None else hi
    return lo, max(lo + 1, hi)


def _infer_min_data_in_leaf_range(n: int) -> tuple[int, int]:
    """Compute [min, max] min_data_in_leaf from dataset size."""
    return max(3, min(100, n // 50)), min(500, max(20, n // 5))


class LgbModel:
    """Wrapper around a ``lightgbm.Booster`` carrying normet metadata."""

    __slots__ = (
        "_booster",
        "backend",
        "feature_names",
        "categorical_features",
        "category_levels",
        "native_nan",
    )

    def __init__(
        self,
        booster: Any,
        feature_names: list[str],
        *,
        categorical_features: list[str] | None = None,
        category_levels: Mapping[str, list[Any]] | None = None,
        native_nan: bool = False,
    ) -> None:
        self._booster = booster
        self.backend = "lightgbm"
        self.feature_names = list(feature_names)
        self.categorical_features = list(categorical_features or ())
        self.category_levels = {str(k): list(v) for k, v in (category_levels or {}).items()}
        self.native_nan = bool(native_nan)

    def __setstate__(self, state: object) -> None:
        dict_state, slots_state = state if isinstance(state, tuple) else (state, None)
        for src in (dict_state, slots_state):
            if isinstance(src, dict):
                for k, v in src.items():
                    if k in type(self).__slots__:
                        object.__setattr__(self, k, v)
        for attr, default in (
            ("categorical_features", []),
            ("category_levels", {}),
            ("native_nan", False),
        ):
            if not hasattr(self, attr):
                object.__setattr__(self, attr, default)

    @property
    def booster(self) -> object:
        """The underlying ``lightgbm.Booster``."""
        return self._booster

    def _prepare_array(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            X_re = X.reindex(columns=self.feature_names)
            if self.category_levels:
                return _encode_frame_for_lgb(
                    X_re, self.feature_names, self.category_levels, native_nan=self.native_nan
                )
            X_arr = np.asarray(X_re, dtype=float)
        else:
            X_arr = np.asarray(X, dtype=float)
        return _sanitize_array(X_arr, self.native_nan)

    def predict(self, X: np.ndarray | pd.DataFrame, num_threads: int | None = None) -> np.ndarray:
        """Predict on ``X`` using the model's stored missing-value policy."""
        X_arr = self._prepare_array(X)
        num_threads = tree_threads(num_threads)
        kwargs = {} if num_threads is None else {"num_threads": max(1, int(num_threads))}
        return np.asarray(self._booster.predict(X_arr, **kwargs), dtype=float).reshape(-1)

    def predict_contrib(
        self, X: np.ndarray | pd.DataFrame, num_threads: int | None = None
    ) -> np.ndarray:
        """Return TreeSHAP feature contributions of shape ``(n_rows, n_features + 1)``."""
        X_arr = self._prepare_array(X)
        kwargs: dict[str, Any] = {"pred_contrib": True}
        if (num_threads := tree_threads(num_threads)) is not None:
            kwargs["num_threads"] = max(1, int(num_threads))
        return np.asarray(self._booster.predict(X_arr, **kwargs), dtype=float).reshape(
            len(X_arr), len(self.feature_names) + 1
        )

    def feature_name(self) -> list[str]:
        """Return predictor column names the model was trained on."""
        return self.feature_names

    def feature_importance(self, importance_type: str = "gain") -> list[float]:
        """Return per-feature importances from the underlying booster."""
        return list(self._booster.feature_importance(importance_type=importance_type))


def save_lgb(model: LgbModel, path: str | Path = ".", filename: str = "automl.joblib") -> str:
    """Persist a LightGBM model to disk via joblib."""
    return save_joblib_model(model, path, filename, "LightGBM", log)


def load_lgb(path: str | Path = ".", filename: str | None = None) -> LgbModel:
    """Load a LightGBM model saved with :func:`save_lgb`."""
    joblib = require("joblib", hint="pip install joblib")
    configure_openmp_passive_wait()
    target = resolve_model_file(path, filename, "LightGBM")
    model = joblib.load(str(target))
    if not isinstance(model, LgbModel):
        raise TypeError(f"Loaded object is not an LgbModel (got {type(model).__name__}).")
    log.info("Loaded LightGBM model from %s", target)
    return model


def _row_dates(df: pd.DataFrame) -> pd.DatetimeIndex | None:
    """Time stamps of the rows, or None if the frame has no complete set."""
    if "date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["date"]):
        dates = pd.DatetimeIndex(df["date"])
    elif isinstance(df.index, pd.DatetimeIndex):
        dates = df.index
    else:
        return None
    if dates.hasnans:
        return None
    return dates if dates.tz is None else dates.tz_convert("UTC").tz_localize(None)


def _day_embargo(dates: pd.DatetimeIndex, n_splits: int) -> int:
    """Time steps in one day, at most a quarter of a fold so that short records keep their data."""
    stamps = np.unique(dates.to_numpy())
    if len(stamps) < 2:
        return 0
    steps = round(float(np.timedelta64(1, "D") / np.median(np.diff(stamps))))
    return min(steps, len(stamps) // (4 * n_splits))


def _tuning_folds(
    df: pd.DataFrame, strategy: str, n_splits: int, embargo: int | None
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Contiguous folds for the hyperparameter search, or None for random ones.

    Neighbouring hours are nearly copies of each other. Random folds put them on both sides,
    so the search rewards trees that memorise the hour and stops boosting late.
    """
    from ..utils.cv import blocked_time_cv

    if strategy == "random":
        return None
    dates = _row_dates(df)
    if strategy == "auto" and (dates is None or dates.nunique() < n_splits):
        return None
    if dates is None:  # asked for blocks: take the rows as ordered in time
        dates = pd.date_range("2000-01-01", periods=len(df), freq="h")
    if embargo is None:
        embargo = _day_embargo(dates, n_splits)
    return list(blocked_time_cv(pd.DataFrame({"date": dates}), n_splits=n_splits, embargo=embargo))


def train_lgb(
    df: pd.DataFrame,
    target: str = "value",
    covariates: list[str] | None = None,
    model_config: dict[str, Any] | None = None,
    seed: int = DEFAULT_SEED,
    verbose: bool = False,
    n_cores: int | None = None,
    native_nan: bool = False,
    sample_weight: str | np.ndarray | pd.Series | None = None,
) -> LgbModel:
    """Train a LightGBM model with CV random hyperparameter search.

    ``model_config["cv_strategy"]`` sets the folds that score a trial. ``"auto"`` (default) uses
    ``"blocked"``, contiguous in time, where the rows carry dates and ``"random"`` otherwise.
    ``cv_embargo`` is the number of time steps left out on each side of a blocked fold; by
    default one day, at most a quarter of a fold.
    """
    covariates, df_sub, df_train, train_mask = prepare_training_frame(df, target, covariates)
    n, n_feat = len(df_train), len(covariates)
    cfg = dict(_DEFAULT_CONFIG)
    if model_config:
        unknown = set(model_config) - _KNOWN_CONFIG_KEYS
        if unknown:
            log.warning(
                "LightGBM backend ignoring unsupported model_config key(s): %s",
                ", ".join(sorted(unknown)),
            )
        cfg.update(model_config)
        if "n_estimators" in model_config and "nrounds" not in model_config:
            cfg["nrounds"] = int(model_config["n_estimators"])

    mono_raw = cfg.get("monotone_constraints")
    mono_list: list[int] | None = None
    if mono_raw is not None:
        if isinstance(mono_raw, Mapping):
            unknown_m = set(mono_raw) - set(covariates)
            if unknown_m:
                raise ValueError(
                    f"`monotone_constraints` contains unknown feature(s): {sorted(unknown_m)}"
                )
            mono_list = [int(mono_raw.get(c, 0)) for c in covariates]
        elif isinstance(mono_raw, Sequence) and not isinstance(mono_raw, (str, bytes)):
            if len(mono_raw) != n_feat:
                raise ValueError(
                    f"`monotone_constraints` length ({len(mono_raw)}) must match covariates ({n_feat})."
                )
            mono_list = [int(v) for v in mono_raw]
        else:
            raise ValueError(
                "`monotone_constraints` must be a sequence of {-1, 0, 1} or a {feature: sign} mapping."
            )
        if any(v not in (-1, 0, 1) for v in mono_list):
            raise ValueError(
                f"`monotone_constraints` entries must be in {{-1, 0, 1}}, got {mono_list}."
            )
    native_nan = bool(cfg.get("native_nan", native_nan))
    cv_strategy = str(cfg["cv_strategy"]).lower()
    if cv_strategy not in ("auto", "random", "blocked"):
        raise ValueError(
            f"Unknown LightGBM `cv_strategy` {cv_strategy!r}; expected 'auto', 'random' or 'blocked'."
        )
    cv_embargo = None if cfg["cv_embargo"] is None else int(cfg["cv_embargo"])
    obj_req = str(cfg.get("objective", "regression")).lower()
    if obj_req not in _OBJECTIVE_DEFAULT_METRIC:
        raise ValueError(
            f"Unsupported LightGBM `objective` {obj_req!r}; expected one of {sorted(_OBJECTIVE_DEFAULT_METRIC)}."
        )
    lgb_objective = "l1" if obj_req == "mae" else obj_req
    eval_metric = (
        str(cfg["metric"]).lower() if cfg.get("metric") else _OBJECTIVE_DEFAULT_METRIC[obj_req]
    )

    alpha_val = (
        0.5 if lgb_objective == "quantile" and cfg.get("alpha") is None else cfg.get("alpha")
    )
    if alpha_val is not None:
        alpha_f = float(alpha_val)
        if lgb_objective == "quantile" and not (0.0 < alpha_f < 1.0):
            raise ValueError(f"Quantile `alpha` must be in (0, 1), got {alpha_f!r}.")
        if lgb_objective == "huber" and alpha_f <= 0.0:
            raise ValueError(f"Huber `alpha` must be > 0, got {alpha_f!r}.")
    tweedie_p = cfg.get("tweedie_variance_power")
    if tweedie_p is not None and not (1.0 < float(tweedie_p) < 2.0):
        raise ValueError(f"`tweedie_variance_power` must be in (1, 2), got {tweedie_p!r}.")
    is_deterministic = bool(cfg.get("deterministic", False))
    weights_vec = resolve_sample_weight(sample_weight, df, df_sub, train_mask)
    leaves_min, leaves_max = _infer_num_leaves_range(n, cfg)
    min_data_low, min_data_high = _infer_min_data_in_leaf_range(n)

    rng = np.random.default_rng(seed)
    lgb = _import_lightgbm()
    cat_cols: list[str] = []
    cat_levels: dict[str, list[Any]] = {}
    for col in covariates:
        s_col = df_train[col]
        if _is_categorical_series(s_col):
            cat_cols.append(col)
            cat_levels[col] = (
                list(s_col.cat.categories)
                if isinstance(s_col.dtype, pd.CategoricalDtype)
                else sorted(set(s_col.dropna().tolist()), key=str)
            )
    if cat_cols:
        x_mat = _encode_frame_for_lgb(
            df_train[covariates], covariates, cat_levels, native_nan=native_nan
        )
    else:
        x_mat = _sanitize_array(np.asarray(df_train[covariates], dtype=float), native_nan)
    y_vec = pd.to_numeric(df_train[target], errors="coerce").to_numpy(dtype=float)
    if np.any(np.isnan(y_vec)):
        raise ValueError("Target column contains NA values.")
    if lgb_objective in ("poisson", "tweedie") and bool(np.any(y_vec < 0.0)):
        raise ValueError(
            f"LightGBM objective {lgb_objective!r} requires non-negative target values, got min={float(np.min(y_vec)):g}."
        )

    ds_kwargs: dict[str, Any] = {
        "label": y_vec,
        "feature_name": list(covariates),
        "free_raw_data": False,
    }
    if weights_vec is not None:
        ds_kwargs["weight"] = weights_vec
    if cat_cols:
        ds_kwargs["categorical_feature"] = [covariates.index(c) for c in cat_cols]
    dtrain = lgb.Dataset(x_mat, **ds_kwargs)

    cv_folds_list = _tuning_folds(df_sub, cv_strategy, int(cfg["cv_folds"]), cv_embargo)
    n_folds = int(cfg["cv_folds"])
    if cv_folds_list is None and n < n_folds:
        raise ValueError(
            f"`cv_folds`={n_folds} but only {n} training row(s) are available; "
            f"{n_folds}-fold CV needs at least {n_folds} training rows. "
            f"Set model_config['cv_folds'] <= {n} or provide more training rows."
        )

    best_score, best_params, best_nrounds = float("inf"), None, cfg["nrounds"]
    emit = log.info if verbose else log.debug
    emit(
        "LightGBM random search: %d trials, %d-fold %s CV, objective=%s, %d predictors (%d cat), %d rows",
        cfg["n_trials"],
        cfg["cv_folds"],
        "random" if cv_folds_list is None else "blocked",
        lgb_objective,
        n_feat,
        len(cat_cols),
        n,
    )
    alias_targets = _METRIC_ALIASES.get(eval_metric, (eval_metric,))
    for i in range(1, cfg["n_trials"] + 1):
        progress.report(i - 1, cfg["n_trials"])
        trial_seed = int(seed) + i * 31
        params: dict[str, Any] = {
            "objective": lgb_objective,
            "metric": eval_metric,
            "verbosity": -1,
            "feature_pre_filter": False,
            "num_threads": auto_train_threads(n, n_feat, n_cores),
            "device_type": "cpu",
            "seed": trial_seed,
            "bagging_seed": trial_seed + 1,
            "feature_fraction_seed": trial_seed + 2,
            "data_random_seed": int(seed),
            "num_leaves": int(rng.integers(leaves_min, leaves_max + 1)),
            "learning_rate": float(rng.uniform(cfg["learning_rate_min"], cfg["learning_rate_max"])),
            "min_data_in_leaf": int(rng.integers(min_data_low, min_data_high + 1)),
            "feature_fraction": float(rng.uniform(0.5, 1.0)),
            "bagging_fraction": float(rng.uniform(0.5, 1.0)),
            "bagging_freq": int(rng.choice([0, 1, 5])),
            "lambda_l1": 0.0 if rng.uniform() < 0.5 else 10.0 ** float(rng.uniform(-3, 1)),
            "lambda_l2": 0.0 if rng.uniform() < 0.5 else 10.0 ** float(rng.uniform(-3, 1)),
            "early_stopping_rounds": cfg["early_stopping_rounds"],
        }
        if alpha_val is not None and lgb_objective in ("quantile", "huber"):
            params["alpha"] = float(alpha_val)
        if tweedie_p is not None and lgb_objective == "tweedie":
            params["tweedie_variance_power"] = float(tweedie_p)
        if mono_list is not None:
            params["monotone_constraints"] = mono_list
        if cfg.get("interaction_constraints") is not None:
            params["interaction_constraints"] = cfg["interaction_constraints"]
        if cfg.get("max_depth") is not None:
            params["max_depth"] = int(cfg["max_depth"])
        if is_deterministic:
            params["deterministic"] = True
            params["force_col_wise"] = True
        cv_kwargs: dict[str, Any] = {
            "params": params,
            "train_set": dtrain,
            "num_boost_round": cfg["nrounds"],
            "stratified": False,
            "seed": seed,
            **(
                {"folds": cv_folds_list}
                if cv_folds_list is not None
                else {"nfold": cfg["cv_folds"]}
            ),
        }
        cv_results = lgb.cv(**cv_kwargs)
        mean_key = next(
            (k for k in cv_results if any(k.endswith(f"{tok}-mean") for tok in alias_targets)), None
        )
        mean_key = mean_key or next((k for k in cv_results if k.endswith("-mean")), None)
        if mean_key is None:
            raise KeyError(f"Expected '*-mean' in CV results, got keys: {list(cv_results)}")
        metric_vals = cv_results[mean_key]
        best_idx = int(np.argmin(metric_vals))
        score, best_iter = float(metric_vals[best_idx]), best_idx + 1
        if score < best_score:
            best_score, best_params, best_nrounds = score, params, best_iter
            emit(
                "  Trial %d/%d: best %s = %.4f (leaves=%d, lr=%.3f, rounds=%d)",
                i,
                cfg["n_trials"],
                eval_metric,
                score,
                params["num_leaves"],
                params["learning_rate"],
                best_nrounds,
            )
        elif verbose and i % 10 == 0:
            log.info(
                "  Trial %d/%d: %s = %.4f (best = %.4f)",
                i,
                cfg["n_trials"],
                eval_metric,
                score,
                best_score,
            )

    if best_params is None:
        raise RuntimeError("LightGBM random search produced no valid trial.")
    emit("Training final model (rounds=%d, leaves=%d)", best_nrounds, best_params["num_leaves"])
    booster = lgb.train(
        params={k: v for k, v in best_params.items() if k != "early_stopping_rounds"},
        train_set=dtrain,
        num_boost_round=best_nrounds,
    )
    return LgbModel(
        booster,
        covariates,
        categorical_features=cat_cols,
        category_levels=cat_levels,
        native_nan=native_nan,
    )


class _LgbBackend:
    """Backend-compatible wrapper around the LightGBM functions."""

    name = "lightgbm"

    def train(
        self,
        df: pd.DataFrame,
        target: str = "value",
        covariates: list[str] | None = None,
        model_config: dict[str, Any] | None = None,
        seed: int = DEFAULT_SEED,
        verbose: bool = False,
        n_cores: int | None = None,
        native_nan: bool = False,
        sample_weight: str | np.ndarray | pd.Series | None = None,
    ) -> LgbModel:
        return train_lgb(
            df,
            target=target,
            covariates=covariates,
            model_config=model_config,
            seed=seed,
            verbose=verbose,
            n_cores=n_cores,
            native_nan=native_nan,
            sample_weight=sample_weight,
        )

    def save(self, model: Any, path: str = ".", filename: str = "automl.joblib") -> str:
        return save_lgb(model, path=path, filename=filename)

    def load(self, path: str = ".", filename: str | None = None) -> LgbModel:
        return load_lgb(path=path, filename=filename)


backend = _LgbBackend()
