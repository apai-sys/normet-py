# src/normet/analysis/verification.py
"""Probabilistic forecast skill scores: pinball loss, exact/fair CRPS, coverage, PIT, reliability."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, overload

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError, DataError
from ..core.hac import newey_west_se_mean
from ..core.verification import (  # noqa: F401 - compatibility exports
    _CRPS_BLOCK_CELLS,
    _aligned_1d,
    _as_quantile_level,
    _column_level,
    _crps_rows,
    _levels_and_values,
    _obs_array,
    _scores,
    _to_float_arr,
    crps_from_quantiles,
    interval_score,
    pinball_loss,
)
from ..utils._config import DEFAULT_SEED

__all__ = [
    "DieboldMarianoResult",
    "pinball_loss",
    "crps_from_quantiles",
    "crps_from_samples",
    "crps_observed",
    "fair_crps_from_samples",
    "crps_skill_score",
    "diebold_mariano_test",
    "interval_score",
    "interval_coverage",
    "pit_diagnostics",
    "calibration_curve",
]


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


@overload
def crps_from_samples(
    samples: pd.DataFrame | np.ndarray[Any, Any] | list,
    obs: Any,
    *,
    return_rows: Literal[False] = False,
) -> float: ...


@overload
def crps_from_samples(
    samples: pd.DataFrame | np.ndarray[Any, Any] | list,
    obs: Any,
    *,
    return_rows: Literal[True],
) -> np.ndarray: ...


def crps_from_samples(
    samples: pd.DataFrame | np.ndarray[Any, Any] | list,
    obs: Any,
    *,
    return_rows: bool = False,
) -> float | np.ndarray:
    """CRPS of ensemble samples against ``obs`` using rank levels ``1/(K+1)..K/(K+1)``."""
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
        raise DataError("One sample is a point prediction: score it with crps_observed.")
    o = _obs_array(obs)
    if s.shape[0] != len(o):
        raise DataError(f"The samples have {s.shape[0]} rows and the observation {len(o)}.")
    mask = np.isfinite(s).all(axis=1) & np.isfinite(o)
    if not mask.any():
        raise DataError("Nothing to score: no finite sample-observation row.")
    k = s.shape[1]
    levels = [i / (k + 1) for i in range(1, k + 1)]
    ranked = np.sort(s[mask], axis=1, kind="stable")
    return _scores(_crps_rows(ranked, levels, o[mask]), mask, return_rows)


def crps_observed(y_pred: Any, y_true: Any) -> float:
    """CRPS reference for a point forecast (equals its MAE)."""
    p, o = _aligned_1d(y_pred, y_true, pred_err="The point forecast must be one value per row.")
    return float(np.mean(np.abs(o - p)))


@overload
def fair_crps_from_samples(
    samples: pd.DataFrame | np.ndarray[Any, Any] | list,
    obs: Any,
    *,
    return_rows: Literal[False] = False,
) -> float: ...


@overload
def fair_crps_from_samples(
    samples: pd.DataFrame | np.ndarray[Any, Any] | list,
    obs: Any,
    *,
    return_rows: Literal[True],
) -> np.ndarray: ...


def fair_crps_from_samples(
    samples: pd.DataFrame | np.ndarray[Any, Any] | list,
    obs: Any,
    *,
    return_rows: bool = False,
) -> float | np.ndarray:
    """Unbiased Fair CRPS (Ferro 2014) of ensemble samples against observations."""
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
        raise DataError("Ensemble diagnostics require at least 2 samples per row.")
    o = _obs_array(obs)
    if s.shape[0] != len(o):
        raise DataError(f"The samples have {s.shape[0]} rows and the observation {len(o)}.")
    mask = np.isfinite(s).all(axis=1) & np.isfinite(o)
    if not mask.any():
        raise DataError("Nothing to score: no finite sample-observation row.")
    s_clean, o_clean = s[mask], o[mask]
    k = s_clean.shape[1]
    s_sorted = np.sort(s_clean, axis=1, kind="stable")
    term_obs = np.mean(np.abs(s_sorted - o_clean[:, None]), axis=1)
    weights = 2.0 * np.arange(1, k + 1, dtype=float) - k - 1.0
    row_scores = term_obs - (s_sorted @ weights) / float(k * (k - 1))
    if return_rows:
        out = np.full(len(o), np.nan, dtype=float)
        out[mask] = row_scores
        return out
    return float(np.mean(row_scores))


@dataclass(frozen=True)
class DieboldMarianoResult(Mapping[str, Any]):
    """Result of :func:`diebold_mariano_test` comparing per-observation loss series."""

    statistic: float
    p_value: float
    mean_diff: float
    se: float
    n: int
    lags: int
    horizon: int | None
    hln_corrected: bool
    alternative: str
    notes: list[str] = field(default_factory=list)

    def __getitem__(self, key: str) -> Any:
        if key == "pvalue":
            return self.p_value
        if key == "dm_stat":
            return self.statistic
        if hasattr(self, key) and not key.startswith("_"):
            return getattr(self, key)
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(
            (
                "statistic",
                "p_value",
                "mean_diff",
                "se",
                "n",
                "lags",
                "horizon",
                "hln_corrected",
                "alternative",
                "notes",
            )
        )

    def __len__(self) -> int:
        return 10

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "statistic": self.statistic,
                    "p_value": self.p_value,
                    "mean_diff": self.mean_diff,
                    "se": self.se,
                    "n": self.n,
                    "lags": self.lags,
                    "horizon": self.horizon,
                    "hln_corrected": self.hln_corrected,
                    "alternative": self.alternative,
                }
            ]
        )


def diebold_mariano_test(
    loss_a: Any,
    loss_b: Any,
    *,
    horizon: int | None = None,
    maxlags: int | None = None,
    bandwidth: str = "andrews",
    hln_correction: bool = True,
    alternative: str = "two-sided",
) -> DieboldMarianoResult:
    """Autocorrelation-robust Diebold–Mariano (1995) / Harvey–Leybourne–Newbold (1997) test.

    Compares ``d_t = loss_a[t] - loss_b[t]``: a positive statistic indicates ``loss_a > loss_b``
    (model B has lower expected loss than model A).

    * For fixed ``h``-step-ahead rolling forecasts, pass ``horizon=h`` (uses Bartlett lag
      ``max(1, h - 1)`` unless ``maxlags`` overrides it, plus the HLN small-sample factor).
    * For blocked cross-validation or retrospective out-of-fold series without a fixed forecast
      horizon, leave ``horizon=None``: long-run variance is estimated via Andrews (1991) or
      Newey–West (1994) Bartlett HAC (`newey_west_se_mean`), without applying a fixed-horizon
      HLN factor.
    """
    from scipy import stats as _stats

    if alternative not in ("two-sided", "greater", "less"):
        raise ConfigError(
            f"`alternative` must be 'two-sided', 'greater', or 'less', got {alternative!r}."
        )
    if horizon is not None and int(horizon) < 1:
        raise ConfigError(f"`horizon` must be >= 1 or None, got {horizon!r}.")

    la, lb = _to_float_arr(loss_a).reshape(-1), _to_float_arr(loss_b).reshape(-1)
    if len(la) != len(lb):
        raise DataError(f"`loss_a` ({len(la)}) and `loss_b` ({len(lb)}) must have equal length.")
    d = la - lb
    d = d[np.isfinite(d)]
    n = int(d.size)
    if n < 5:
        raise DataError(f"diebold_mariano_test requires at least 5 finite paired losses, got {n}.")

    d_bar = float(np.mean(d))
    notes: list[str] = []
    if horizon is not None:
        h = int(horizon)
        lags_req = int(maxlags) if maxlags is not None else max(0, min(h - 1, n // 10))
        dc = d - d_bar
        lrv = float(np.dot(dc, dc) / n)
        for lag in range(1, lags_req + 1):
            w = 1.0 - float(lag) / float(lags_req + 1)
            lrv += 2.0 * w * float(np.dot(dc[lag:], dc[:-lag]) / n)
        se = float(np.sqrt(max(lrv, 0.0) / float(n)))
        lags_used = lags_req
        apply_hln = bool(hln_correction)
    else:
        se, lags_used = newey_west_se_mean(d, maxlags=maxlags, bandwidth=bandwidth)
        h = 1
        apply_hln = False
        if hln_correction:
            notes.append(
                "horizon=None (blocked/OOF evaluation): Bartlett HAC SE used without fixed-horizon HLN factor."
            )

    if not np.isfinite(se) or se <= 1e-18:
        stat = 0.0 if abs(d_bar) <= 1e-18 else float(np.sign(d_bar) * np.inf)
    else:
        stat = d_bar / se
        if apply_hln:
            corr_sq = (float(n) + 1.0 - 2.0 * float(h) + float(h * (h - 1)) / float(n)) / float(n)
            if corr_sq > 0.0:
                stat *= float(np.sqrt(corr_sq))
            else:
                apply_hln = False
                notes.append("HLN factor non-positive for given (n, horizon); raw HAC DM used.")

    df = max(n - 1, 1)
    if not np.isfinite(stat):
        if stat == 0.0:
            p_val = 1.0
        elif alternative == "two-sided":
            p_val = 0.0
        elif alternative == "greater":
            p_val = 0.0 if stat > 0 else 1.0
        else:
            p_val = 0.0 if stat < 0 else 1.0
    elif alternative == "two-sided":
        p_val = float(2.0 * _stats.t.sf(abs(stat), df=df))
    elif alternative == "greater":
        p_val = float(_stats.t.sf(stat, df=df))
    else:
        p_val = float(_stats.t.cdf(stat, df=df))

    return DieboldMarianoResult(
        statistic=float(stat),
        p_value=p_val,
        mean_diff=d_bar,
        se=float(se),
        n=n,
        lags=int(lags_used),
        horizon=int(horizon) if horizon is not None else None,
        hln_corrected=apply_hln,
        alternative=alternative,
        notes=notes,
    )


def crps_skill_score(crps_model: float, crps_reference: float) -> float:
    """Continuous Ranked Probability Skill Score ``1 - CRPS_model / CRPS_ref``."""
    cm, cr = float(crps_model), float(crps_reference)
    if not np.isfinite(cm) or not np.isfinite(cr):
        raise DataError("Both `crps_model` and `crps_reference` must be finite floats.")
    if cr <= 0.0:
        raise DataError(f"`crps_reference` must be strictly positive, got {crps_reference!r}.")
    return float(1.0 - cm / cr)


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


def _pit_effective_n(pit_vals: np.ndarray) -> float:
    """Bartlett HAC effective sample size ``n_eff <= n`` for dependent PIT series."""
    n = len(pit_vals)
    if n < 8:
        return float(n)
    se_hac, _ = newey_west_se_mean(pit_vals, bandwidth="andrews")
    var_iid = float(np.var(pit_vals, ddof=1))
    if not np.isfinite(se_hac) or se_hac <= 0.0 or var_iid <= 0.0:
        return float(n)
    lrv_ratio = (float(n) * (se_hac**2)) / var_iid
    return float(np.clip(float(n) / max(1.0, lrv_ratio), 2.0, float(n)))


def pit_diagnostics(
    samples: pd.DataFrame | np.ndarray[Any, Any] | list,
    obs: Any,
    *,
    n_bins: int = 10,
    seed: int = DEFAULT_SEED,
    autocorr_adjust: bool = False,
) -> dict[str, Any]:
    """Randomized Probability Integral Transform (PIT) uniformity diagnostics.

    Includes both classical i.i.d. KS/chi-square p-values and Andrews Bartlett-HAC
    effective sample size (``n_eff``, ``ks_pvalue_eff``, ``chisq_pvalue_eff``) for
    serially correlated hourly air-quality verification records. Pass
    ``autocorr_adjust=True`` to drive ``diagnosis`` from the effective-sample-size
    tests rather than the i.i.d. ones.
    """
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
    density = counts.astype(float) / max(float(n) * (1.0 / float(nb)), 1e-12)
    mean_p, std_p = float(np.mean(pit_vals)), float(np.std(pit_vals, ddof=1)) if n > 1 else 0.0
    ks_res = _stats.kstest(pit_vals, "uniform")
    ks_stat, ks_pval = float(ks_res.statistic), float(ks_res.pvalue)
    exp_per_bin = float(n) / float(nb)
    chisq_stat = float(np.sum((counts.astype(float) - exp_per_bin) ** 2) / max(exp_per_bin, 1e-12))
    chisq_pval = float(_stats.chi2.sf(chisq_stat, df=nb - 1))

    n_eff = _pit_effective_n(pit_vals)
    scale_eff = n_eff / max(float(n), 1.0)
    chisq_stat_eff = chisq_stat * scale_eff
    chisq_pval_eff = float(_stats.chi2.sf(chisq_stat_eff, df=nb - 1))
    ks_pval_eff = float(_stats.kstwo.sf(ks_stat, int(max(2, round(n_eff))))) if n >= 2 else ks_pval
    u_std = float(1.0 / np.sqrt(12.0))

    n_diag = n_eff if autocorr_adjust else float(n)
    ks_use = ks_pval_eff if autocorr_adjust else ks_pval
    chisq_use = chisq_pval_eff if autocorr_adjust else chisq_pval
    exp_use = n_diag / float(nb)
    uniform_ok = ks_use >= 0.05 and (exp_use < 5.0 or chisq_use >= 0.01)
    if uniform_ok:
        diag = "well_calibrated"
    else:
        # Unif(0,1) standard errors: SE(mean) = 1/sqrt(12*n_diag), SE(std) = 1/sqrt(60*n_diag)
        z_mean = abs(mean_p - 0.5) * float(np.sqrt(12.0 * n_diag))
        z_std = abs(std_p - u_std) * float(np.sqrt(60.0 * n_diag)) if n > 1 else 0.0
        if z_mean < 2.5 and z_std < 2.5:
            diag = "miscalibrated"
        elif (z_mean >= 2.5 or abs(mean_p - 0.5) > 0.08) and (z_mean >= z_std or z_std < 2.5):
            diag = "biased"
        else:
            diag = "under_dispersed" if std_p > u_std else "over_dispersed"
    return {
        "pit": pit_vals,
        "pit_values": pit_vals,
        "counts": counts,
        "hist_counts": counts,
        "density": density,
        "edges": edges,
        "mean": mean_p,
        "std": std_p,
        "n": int(n),
        "n_eff": float(n_eff),
        "ks_stat": ks_stat,
        "ks_pvalue": ks_pval,
        "ks_p_value": ks_pval,
        "ks_pvalue_eff": ks_pval_eff,
        "chisq_stat": chisq_stat,
        "chisq_pvalue": chisq_pval,
        "chisq_p_value": chisq_pval,
        "chisq_stat_eff": chisq_stat_eff,
        "chisq_pvalue_eff": chisq_pval_eff,
        "diagnosis": diag,
    }


def calibration_curve(
    y_pred: Any,
    y_true: Any,
    *,
    n_bins: int = 10,
    strategy: str = "quantile",
    pred_quantiles: pd.DataFrame | np.ndarray[Any, Any] | None = None,
    quantiles: Sequence[float] | None = None,
    envelope: tuple[float, float] = (0.10, 0.90),
) -> pd.DataFrame:
    """Compute binned prediction reliability, conditional bias, and optional quantile envelopes.

    When ``pred_quantiles`` is supplied (a DataFrame with ``qNNN`` columns or a 2-D array
    paired with ``quantiles=``), each bin also averages the predicted lower and upper
    envelope quantiles (``pred_p10`` / ``pred_p90`` by default) over the exact same row
    subset as ``obs_p10`` / ``obs_p90``.
    """
    if int(n_bins) < 2:
        raise DataError("`n_bins` must be at least 2.")
    if strategy not in ("quantile", "uniform"):
        raise DataError(f"`strategy` must be 'quantile' or 'uniform', got {strategy!r}.")
    if len(envelope) != 2 or not (0.0 < float(envelope[0]) < float(envelope[1]) < 1.0):
        raise ConfigError(f"`envelope` must satisfy 0 < q_lo < q_hi < 1, got {envelope!r}.")
    q_lo, q_hi = float(envelope[0]), float(envelope[1])
    lo_tag, hi_tag = f"p{int(round(q_lo * 100))}", f"p{int(round(q_hi * 100))}"

    p_raw = _to_float_arr(y_pred).reshape(-1)
    o_raw = _obs_array(y_true)
    if len(p_raw) != len(o_raw):
        raise DataError(f"The forecast has {len(p_raw)} rows and the observation {len(o_raw)}.")
    mask = np.isfinite(p_raw) & np.isfinite(o_raw)

    q_lo_pred: np.ndarray | None = None
    q_hi_pred: np.ndarray | None = None
    if pred_quantiles is not None:
        q_mat, q_levs = _levels_and_values(
            pred_quantiles, list(quantiles) if quantiles is not None else None
        )
        if q_mat.shape[0] != len(o_raw):
            raise DataError(
                f"`pred_quantiles` has {q_mat.shape[0]} rows and `y_true` has {len(o_raw)}."
            )
        mask &= np.isfinite(q_mat).all(axis=1)
        lev_arr = np.asarray(q_levs, dtype=float)
        ord_l = np.argsort(lev_arr, kind="stable")
        lev_sorted = lev_arr[ord_l]
        q_sorted = q_mat[:, ord_l]
        q_lo_all = np.array(
            [np.interp(q_lo, lev_sorted, q_sorted[i]) for i in range(len(o_raw))], dtype=float
        )
        q_hi_all = np.array(
            [np.interp(q_hi, lev_sorted, q_sorted[i]) for i in range(len(o_raw))], dtype=float
        )
        q_lo_pred = q_lo_all[mask]
        q_hi_pred = q_hi_all[mask]

    if not mask.any():
        raise DataError("Nothing to score: no finite forecast-observation row.")
    pm, om = p_raw[mask], o_raw[mask]
    nb = int(n_bins)
    edges = np.unique(
        np.quantile(pm, np.linspace(0.0, 1.0, nb + 1))
        if strategy == "quantile"
        else np.linspace(float(pm.min()), float(pm.max()), nb + 1)
    )

    def _row(
        b: int,
        pb: np.ndarray,
        ob: np.ndarray,
        qlb: np.ndarray | None = None,
        qhb: np.ndarray | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "bin": b,
            "n": int(len(pb)),
            "pred_mean": float(np.mean(pb)),
            "obs_mean": float(np.mean(ob)),
            "bias": float(np.mean(pb - ob)),
            "rmse": float(np.sqrt(np.mean((pb - ob) ** 2))),
            f"obs_{lo_tag}": float(np.percentile(ob, 100.0 * q_lo)),
            f"obs_{hi_tag}": float(np.percentile(ob, 100.0 * q_hi)),
        }
        if qlb is not None and qhb is not None:
            out[f"pred_{lo_tag}"] = float(np.mean(qlb))
            out[f"pred_{hi_tag}"] = float(np.mean(qhb))
        return out

    if len(edges) < 2:
        return pd.DataFrame([_row(0, pm, om, q_lo_pred, q_hi_pred)])
    bin_idx = np.clip(np.searchsorted(edges, pm, side="left") - 1, 0, len(edges) - 2)
    return pd.DataFrame(
        [
            _row(
                k,
                pm[sel],
                om[sel],
                None if q_lo_pred is None else q_lo_pred[sel],
                None if q_hi_pred is None else q_hi_pred[sel],
            )
            for k in range(len(edges) - 1)
            if np.any(sel := bin_idx == k)
        ]
    )
