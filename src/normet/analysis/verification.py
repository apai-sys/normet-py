# src/normet/analysis/verification.py
"""Probabilistic forecast skill scores: pinball loss, exact/fair CRPS, coverage, PIT, reliability."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError, DataError
from ..utils._config import DEFAULT_SEED

__all__ = [
    "pinball_loss",
    "crps_from_quantiles",
    "crps_from_samples",
    "crps_observed",
    "fair_crps_from_samples",
    "crps_skill_score",
    "interval_score",
    "interval_coverage",
    "pit_diagnostics",
    "calibration_curve",
]


def _as_quantile_level(q: Any, what: str = "quantile level") -> float:
    try:
        level = float(q)
    except (TypeError, ValueError):
        raise DataError(f"{what} {q!r} is not a number.") from None
    if not (0.0 < level < 1.0):
        raise DataError(f"{what} must be in (0, 1): got {level}")
    return level


def _column_level(name: Any) -> float:
    s = str(name)
    return (
        float(int(s[1:])) / 1000.0
        if (s.startswith("q") and s[1:].isdigit())
        else _as_quantile_level(name, f"the quantile label {name!r}")
    )


def _to_float_arr(x: Any) -> np.ndarray:
    return (
        x.to_numpy(dtype=float)
        if isinstance(x, (pd.DataFrame, pd.Series))
        else np.asarray(x, dtype=float)
    )


def _obs_array(obs: Any) -> np.ndarray:
    o = _to_float_arr(obs)
    if o.ndim != 1:
        raise DataError("The observation must be one value per row.")
    return o


def _aligned_1d(
    preds: Any, obs: Any, *, pred_err: str, flatten: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    p = _to_float_arr(preds)
    if flatten:
        p = p.reshape(-1)
    elif p.ndim != 1:
        raise DataError(pred_err)
    o = _obs_array(obs)
    if len(p) != len(o):
        raise DataError(f"The forecast has {len(p)} rows and the observation {len(o)}.")
    mask = np.isfinite(p) & np.isfinite(o)
    if not mask.any():
        raise DataError("Nothing to score: no finite forecast-observation row.")
    return p[mask], o[mask]


def _levels_and_values(
    preds: pd.DataFrame | np.ndarray[Any, Any] | list, quantiles: None | list[Any]
) -> tuple[np.ndarray, list[float]]:
    p: np.ndarray
    if isinstance(preds, pd.DataFrame):
        if quantiles is None:
            names = sorted(
                c
                for c in preds.columns
                if isinstance(c, str) and c.startswith("q") and c[1:].isdigit()
            )
            if len(names) < 2:
                raise DataError(
                    "A quantile frame needs its levels labelled qNNN (e.g. q025, q500, q975): pass quantiles= to name them."
                )
        else:
            names = [str(c) for c in quantiles]
            missing = [c for c in names if c not in preds.columns]
            if missing:
                raise DataError(f"No such column(s) in the frame: {missing}")
        levels = [_column_level(c) for c in names]
        p = preds[names].to_numpy(dtype=float)
    else:
        p = np.asarray(preds, dtype=float)
        if p.ndim == 1:
            raise DataError("One level is a point prediction: score it with crps_observed.")
        if p.ndim != 2:
            raise DataError("A quantile array needs a shape (rows, levels).")
        if quantiles is None:
            raise DataError("An array of quantiles needs quantiles= to say what level each is.")
        if len(quantiles) != p.shape[1]:
            raise DataError(f"{len(quantiles)} levels for a table of {p.shape[1]} levels.")
        levels = [_as_quantile_level(q) for q in quantiles]
    if p.shape[0] == 0:
        raise DataError("Nothing to score: the record is empty.")
    if len(set(levels)) != len(levels):
        raise DataError("The quantile levels repeat.")
    return p, levels


def _row_crps(vs: np.ndarray, tv: np.ndarray, y: float) -> float:
    """Exact piecewise-linear quantile CDF integral ``int (F(x) - 1{x >= y})^2 dx`` for one row."""
    order = np.argsort(vs, kind="stable")
    vs, tv = vs[order], tv[order].astype(float)
    v, inv = np.unique(vs, return_inverse=True)
    m = v.size
    lo, hi = np.full(m, np.inf), np.zeros(m)
    np.minimum.at(lo, inv, tv)
    np.maximum.at(hi, inv, tv)
    grid = np.unique(np.concatenate([v, [y]]))
    pos = np.searchsorted(v, grid, side="right") - 1

    left, right = np.zeros(grid.size), np.zeros(grid.size)
    below, above, at_min, at_max = grid < v[0], grid > v[-1], grid == v[0], grid == v[-1]
    between = ~(below | above | at_min | at_max)
    k = np.clip(pos, 0, max(m - 2, 0))
    denom = v[k + 1] - v[k] if m >= 2 else np.zeros(k.size)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(denom > 0, (grid - v[k]) / np.where(denom > 0, denom, 1.0), 0.0)
    line = hi[k] + t * (lo[k + 1] - hi[k]) if m >= 2 else np.zeros(grid.size)
    at_value, idx = np.isin(grid, v), np.clip(pos, 0, m - 1)
    left[between] = np.where(at_value[between], lo[idx[between]], line[between])
    right[between] = np.where(at_value[between], hi[idx[between]], line[between])
    if m == 1:
        left[at_min], right[at_min] = 0.0, 1.0
    else:
        right[at_min], left[at_max], right[at_max] = hi[0], lo[-1], 1.0
    left[above] = right[above] = 1.0

    a, b, d = right[:-1], left[1:], np.diff(grid)
    c = a - (grid[:-1] >= y).astype(float)
    slope = np.where(d > 0, (b - a) / np.where(d > 0, d, 1.0), 0.0)
    return float((c * c * d + c * slope * d * d + (slope * slope * d * d * d) / 3.0).sum())


def _neumaier_sum(values: Iterable[float]) -> float:
    """Neumaier-compensated float sum in iteration order, as CPython 3.12+'s ``sum``.

    Spelled out rather than calling ``sum``: Python 3.12 made the built-in
    compensate (gh-100425) where 3.10/3.11 add sequentially, so the same rows
    scored a last-bit different mean depending on the interpreter. The first
    term enters as ``0 + x``, later terms carry Neumaier's correction, and the
    correction is added at the end only when it is non-zero and finite, which
    is CPython's rule; ``crps_rows`` in the Rust kernel follows the same steps.
    """
    it = iter(values)
    first = next(it, None)
    if first is None:
        return 0.0
    total, comp = 0.0 + float(first), 0.0
    for x in it:
        t = total + x
        comp += (total - t) + x if abs(total) >= abs(x) else (x - t) + total
        total = t
    if comp != 0.0 and np.isfinite(comp):
        total += comp
    return total


def _crps_rows(q: np.ndarray, levels: list[float], y: np.ndarray) -> float:
    tau = np.asarray(levels, dtype=float)
    return _neumaier_sum(_row_crps(q[i], tau, y[i]) for i in range(q.shape[0])) / q.shape[0]


def _crps_rows_rust(q: np.ndarray, levels: list[float], y: np.ndarray) -> float:
    from ..utils._rust import call_reducing, rust_core

    return float(
        call_reducing(
            rust_core().crps_rows,
            np.ascontiguousarray(q, dtype=float),
            np.ascontiguousarray(levels, dtype=float),
            np.ascontiguousarray(y, dtype=float),
        )
    )


def _check_backend(backend: str) -> None:
    if backend not in ("python", "rust"):
        raise ConfigError(f"`backend` must be 'python' or 'rust', got {backend!r}.")


def _sample_matrix_and_obs(
    samples: pd.DataFrame | np.ndarray[Any, Any] | list,
    obs: Any,
    *,
    min_samples_msg: str = "Ensemble diagnostics require at least 2 samples per row.",
) -> tuple[np.ndarray, np.ndarray]:
    s = (
        samples.to_numpy(dtype=float)
        if isinstance(samples, pd.DataFrame)
        else np.asarray(samples, dtype=float)
    )
    if s.ndim == 1:
        s = s[:, None]
    if s.ndim != 2:
        raise DataError("The ensemble needs a shape (rows, samples).")
    if s.shape[1] < 2:
        raise DataError(min_samples_msg)
    o = _obs_array(obs)
    if s.shape[0] != len(o):
        raise DataError(f"The samples have {s.shape[0]} rows and the observation {len(o)}.")
    mask = np.isfinite(s).all(axis=1) & np.isfinite(o)
    if not mask.any():
        raise DataError("Nothing to score: no finite sample-observation row.")
    return s[mask], o[mask]


def pinball_loss(preds: Any, obs: Any, q: float) -> float:
    """Mean quantile (pinball) loss of ``preds`` against ``obs`` at level ``q``."""
    level = _as_quantile_level(q)
    p, o = _aligned_1d(
        preds, obs, pred_err="A single quantile's forecast must be one value per row."
    )
    r = o - p
    return float(np.mean(np.maximum(level * r, (level - 1.0) * r)))


def crps_from_quantiles(
    preds: pd.DataFrame | np.ndarray[Any, Any] | list,
    obs: Any,
    quantiles: None | list[float] = None,
    *,
    backend: str = "python",
    rearrange: bool = False,
) -> float:
    """Exact CRPS of a piecewise-linear quantile forecast against ``obs``."""
    _check_backend(backend)
    p, lev = _levels_and_values(preds, quantiles)
    o = _obs_array(obs)
    if p.shape[0] != len(o):
        raise DataError(f"The quantiles have {p.shape[0]} rows and the observation {len(o)}.")
    mask = np.isfinite(p).all(axis=1) & np.isfinite(o)
    if not mask.any():
        raise DataError("Nothing to score: no finite forecast-observation row.")
    p_clean = p[mask]
    if rearrange:
        lev_order = np.argsort(np.asarray(lev, dtype=float), kind="stable")
        lev = [lev[int(i)] for i in lev_order]
        p_clean = np.sort(p_clean[:, lev_order], axis=1, kind="stable")
    return (_crps_rows_rust if backend == "rust" else _crps_rows)(p_clean, lev, o[mask])


def crps_from_samples(
    samples: pd.DataFrame | np.ndarray[Any, Any] | list, obs: Any, *, backend: str = "python"
) -> float:
    """CRPS of ensemble samples against ``obs`` using rank levels ``1/(K+1)..K/(K+1)``."""
    _check_backend(backend)
    s_clean, o_clean = _sample_matrix_and_obs(
        samples,
        obs,
        min_samples_msg="One sample is a point prediction: score it with crps_observed.",
    )
    k = s_clean.shape[1]
    levels = [i / (k + 1) for i in range(1, k + 1)]
    s_sorted = np.sort(s_clean, axis=1, kind="stable")
    return (_crps_rows_rust if backend == "rust" else _crps_rows)(s_sorted, levels, o_clean)


def crps_observed(y_pred: Any, y_true: Any) -> float:
    """CRPS reference for a point forecast (equals its MAE)."""
    p, o = _aligned_1d(y_pred, y_true, pred_err="The point forecast must be one value per row.")
    return float(np.mean(np.abs(o - p)))


def fair_crps_from_samples(samples: pd.DataFrame | np.ndarray[Any, Any] | list, obs: Any) -> float:
    """Unbiased Fair CRPS (Ferro 2014) of ensemble samples against observations."""
    s_clean, o_clean = _sample_matrix_and_obs(samples, obs)
    k = s_clean.shape[1]
    s_sorted = np.sort(s_clean, axis=1, kind="stable")
    term_obs = np.mean(np.abs(s_sorted - o_clean[:, None]), axis=1)
    weights = 2.0 * np.arange(1, k + 1, dtype=float) - k - 1.0
    return float(np.mean(term_obs - (s_sorted @ weights) / float(k * (k - 1))))


def crps_skill_score(crps_model: float, crps_reference: float) -> float:
    """Continuous Ranked Probability Skill Score ``1 - CRPS_model / CRPS_ref``."""
    cm, cr = float(crps_model), float(crps_reference)
    if not np.isfinite(cm) or not np.isfinite(cr):
        raise DataError("Both `crps_model` and `crps_reference` must be finite floats.")
    if cr <= 0.0:
        raise DataError(f"`crps_reference` must be strictly positive, got {crps_reference!r}.")
    return float(1.0 - cm / cr)


def interval_score(
    lower: Any, upper: Any, obs: Any, alpha: float = 0.1, *, rearrange: bool = False
) -> float:
    """Proper Winkler / Gneiting-Raftery (2007) interval score for ``(1 - alpha)`` intervals."""
    level = _as_quantile_level(alpha, "alpha")
    lo, hi, o = _to_float_arr(lower).reshape(-1), _to_float_arr(upper).reshape(-1), _obs_array(obs)
    if not (len(lo) == len(hi) == len(o)):
        raise DataError(
            f"Length mismatch among lower ({len(lo)}), upper ({len(hi)}), and obs ({len(o)})."
        )
    mask = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(o)
    if not mask.any():
        raise DataError("Nothing to score: no finite interval-observation row.")
    lm, hm, om = lo[mask], hi[mask], o[mask]
    if rearrange:
        lm, hm = np.minimum(lm, hm), np.maximum(lm, hm)
    if np.any(lm > hm):
        raise DataError("Lower interval bound exceeds upper bound.")
    penalty = (2.0 / level) * (np.where(om < lm, lm - om, 0.0) + np.where(om > hm, om - hm, 0.0))
    return float(np.mean((hm - lm) + penalty))


def interval_coverage(
    preds: pd.DataFrame | None = None,
    obs: Any = None,
    *,
    lower: Any = None,
    upper: Any = None,
    alpha: float | None = None,
    pairs: Sequence[tuple[str, str, float]] | None = None,
    rearrange: bool = False,
) -> pd.DataFrame:
    """Evaluate prediction interval empirical coverage, sharpness, and Winkler score."""
    o = _obs_array(obs)

    def _eval_one(
        name: str, lo_arr: np.ndarray, hi_arr: np.ndarray, a_val: float | None
    ) -> dict[str, Any]:
        mask = np.isfinite(lo_arr) & np.isfinite(hi_arr) & np.isfinite(o)
        if not mask.any():
            raise DataError(f"Interval {name!r} has no finite rows to evaluate.")
        lm, hm, om = lo_arr[mask], hi_arr[mask], o[mask]
        if rearrange:
            lm, hm = np.minimum(lm, hm), np.maximum(lm, hm)
        if np.any(lm > hm):
            raise DataError(f"Lower bound exceeds upper bound in interval {name!r}.")
        emp, widths = float(np.mean((om >= lm) & (om <= hm))), hm - lm
        nom = float(1.0 - float(a_val)) if a_val is not None else float("nan")
        return {
            "interval": name,
            "nominal_coverage": nom,
            "empirical_coverage": emp,
            "coverage_error": emp - nom if a_val is not None else float("nan"),
            "mean_width": float(np.mean(widths)),
            "median_width": float(np.median(widths)),
            "interval_score": interval_score(lm, hm, om, alpha=float(a_val))
            if a_val is not None
            else float("nan"),
            "n": int(mask.sum()),
        }

    if lower is not None and upper is not None:
        lo_a, hi_a = (
            np.asarray(lower, dtype=float).reshape(-1),
            np.asarray(upper, dtype=float).reshape(-1),
        )
        if len(lo_a) != len(o) or len(hi_a) != len(o):
            raise DataError("`lower`, `upper`, and `obs` must have the same length.")
        if alpha is not None:
            _as_quantile_level(alpha, "alpha")
        return pd.DataFrame([_eval_one("custom", lo_a, hi_a, alpha)])

    if not isinstance(preds, pd.DataFrame):
        raise DataError("Pass a DataFrame to `preds` or explicit `lower`/`upper` arrays.")
    if len(preds) != len(o):
        raise DataError(f"`preds` has {len(preds)} rows and `obs` has {len(o)}.")
    q_cols_all = sorted(
        (
            (_column_level(c), str(c))
            for c in preds.columns
            if isinstance(c, str) and c.startswith("q") and c[1:].isdigit()
        ),
        key=lambda item: item[0],
    )
    preds_work = preds
    if rearrange and len(q_cols_all) >= 2:
        ordered_names = [col for _, col in q_cols_all]
        mat = np.column_stack(
            [pd.to_numeric(preds[c], errors="coerce").to_numpy(dtype=float) for c in ordered_names]
        )
        fin_rows = np.isfinite(mat).all(axis=1)
        if np.any(fin_rows):
            mat[fin_rows] = np.sort(mat[fin_rows], axis=1, kind="stable")
        preds_work = preds.copy()
        for j, col_name in enumerate(ordered_names):
            preds_work[col_name] = mat[:, j]

    if pairs is not None:
        spec_pairs = [
            (str(lo_c), str(hi_c), _as_quantile_level(a_c, "alpha")) for lo_c, hi_c, a_c in pairs
        ]
    else:
        by_level = {round(lvl, 6): col for lvl, col in q_cols_all}
        used: set[str] = set()
        spec_pairs = []
        for lvl, lo_col in q_cols_all:
            hi_col = by_level.get(round(1.0 - lvl, 6))
            if lo_col not in used and lvl < 0.5 and hi_col is not None and hi_col != lo_col:
                used.update({lo_col, hi_col})
                spec_pairs.append((lo_col, hi_col, float(2.0 * lvl)))
    if not spec_pairs:
        raise DataError("No symmetric quantile pairs or interval bounds found to evaluate.")
    rows = []
    for lo_col, hi_col, a_c in spec_pairs:
        for col in (lo_col, hi_col):
            if col not in preds_work.columns:
                raise DataError(f"Column {col!r} not found in `preds`.")
        rows.append(
            _eval_one(
                f"{lo_col}..{hi_col}",
                pd.to_numeric(preds_work[lo_col], errors="coerce").to_numpy(dtype=float),
                pd.to_numeric(preds_work[hi_col], errors="coerce").to_numpy(dtype=float),
                a_c,
            )
        )
    return pd.DataFrame(rows)


def pit_diagnostics(
    samples: pd.DataFrame | np.ndarray[Any, Any] | list,
    obs: Any,
    *,
    n_bins: int = 10,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Randomized Probability Integral Transform (PIT) uniformity diagnostics."""
    from scipy import stats as _stats

    if int(n_bins) < 2:
        raise DataError("`n_bins` must be at least 2.")
    s_clean, o_clean = _sample_matrix_and_obs(samples, obs)
    n, k = s_clean.shape
    c_lt = np.sum(s_clean < o_clean[:, None], axis=1).astype(float)
    c_eq = np.sum(s_clean == o_clean[:, None], axis=1).astype(float)
    pit_vals = np.clip(
        (c_lt + np.random.default_rng(seed).uniform(0.0, 1.0, size=n) * (c_eq + 1.0))
        / float(k + 1),
        0.0,
        1.0,
    )
    nb = int(n_bins)
    counts, edges = np.histogram(pit_vals, bins=nb, range=(0.0, 1.0))
    mean_p, std_p = float(np.mean(pit_vals)), float(np.std(pit_vals, ddof=1)) if n > 1 else 0.0
    ks_res = _stats.kstest(pit_vals, "uniform")
    ks_stat, ks_pval = float(ks_res.statistic), float(ks_res.pvalue)
    exp_per_bin = float(n) / float(nb)
    chisq_stat = float(np.sum((counts.astype(float) - exp_per_bin) ** 2) / max(exp_per_bin, 1e-12))
    chisq_pval = float(_stats.chi2.sf(chisq_stat, df=nb - 1))
    u_std = float(1.0 / np.sqrt(12.0))

    uniform_ok = ks_pval >= 0.05 and (exp_per_bin < 5.0 or chisq_pval >= 0.01)
    if uniform_ok:
        diag = "well_calibrated"
    else:
        # Exact Unif(0,1) standard errors: SE(mean) = 1/sqrt(12*n), SE(std) = 1/sqrt(60*n)
        z_mean = abs(mean_p - 0.5) * float(np.sqrt(12.0 * n))
        z_std = abs(std_p - u_std) * float(np.sqrt(60.0 * n)) if n > 1 else 0.0
        if z_mean < 2.5 and z_std < 2.5:
            diag = "miscalibrated"
        elif (z_mean >= 2.5 or abs(mean_p - 0.5) > 0.08) and (z_mean >= z_std or z_std < 2.5):
            diag = "biased"
        else:
            diag = "under_dispersed" if std_p > u_std else "over_dispersed"
    return {
        "pit": pit_vals,
        "counts": counts,
        "edges": edges,
        "mean": mean_p,
        "std": std_p,
        "ks_stat": ks_stat,
        "ks_pvalue": ks_pval,
        "chisq_stat": chisq_stat,
        "chisq_pvalue": chisq_pval,
        "diagnosis": diag,
    }


def calibration_curve(
    y_pred: Any, y_true: Any, *, n_bins: int = 10, strategy: str = "quantile"
) -> pd.DataFrame:
    """Compute binned prediction reliability and conditional-bias diagnostics."""
    if int(n_bins) < 2:
        raise DataError("`n_bins` must be at least 2.")
    if strategy not in ("quantile", "uniform"):
        raise DataError(f"`strategy` must be 'quantile' or 'uniform', got {strategy!r}.")
    pm, om = _aligned_1d(y_pred, y_true, pred_err="", flatten=True)
    nb = int(n_bins)
    edges = np.unique(
        np.quantile(pm, np.linspace(0.0, 1.0, nb + 1))
        if strategy == "quantile"
        else np.linspace(float(pm.min()), float(pm.max()), nb + 1)
    )

    def _row(b: int, pb: np.ndarray, ob: np.ndarray) -> dict[str, Any]:
        return {
            "bin": b,
            "n": int(len(pb)),
            "pred_mean": float(np.mean(pb)),
            "obs_mean": float(np.mean(ob)),
            "bias": float(np.mean(pb - ob)),
            "rmse": float(np.sqrt(np.mean((pb - ob) ** 2))),
            "obs_p10": float(np.percentile(ob, 10.0)),
            "obs_p90": float(np.percentile(ob, 90.0)),
        }

    if len(edges) < 2:
        return pd.DataFrame([_row(0, pm, om)])
    bin_idx = np.clip(np.searchsorted(edges, pm, side="left") - 1, 0, len(edges) - 2)
    return pd.DataFrame(
        [_row(k, pm[sel], om[sel]) for k in range(len(edges) - 1) if np.any(sel := bin_idx == k)]
    )
