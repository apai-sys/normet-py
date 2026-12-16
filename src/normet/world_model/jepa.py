"""A linear latent state-space model of windowed features ("AC-JEPA"), with an SCM on top.

The name follows the joint-embedding predictive idea, but the model learns no
encoder and has no joint-embedding training objective (cf. Assran et al. 2023).
It works in five steps:

1. Each window of ``patch_length`` hours is summarised by fixed spectral and
   lag statistics: mean, sd, quartiles, slope, the RMS of the first
   difference, end-minus-start, and one harmonic. For several species, log
   ratios are added.
2. The summaries are standardised and projected onto principal components,
   which give the latent state ``S``.
3. A state model ridge-regresses ``S_p`` on calendar and met terms.
4. A transition model ridge-regresses ``S_p`` on ``[S_{p-1}, W_{p-1}, C_p, W_p]``,
   a VARX.
5. Anomaly scores are shrinkage-covariance Mahalanobis norms of the
   innovations, robustly standardised.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from ..analysis.diagnostics import counterfactual_separability_audit
from ..analysis.events import _intervals_from_mask
from ..causal._common import solve_simplex_weights_fast
from ..core.hac import newey_west_se_mean
from ..utils._config import DEFAULT_SEED
from ._common import (
    _align_timestamp,
    _blocked_folds,
    _build_calendar_basis,
    _build_met_design,
    _calendar_basis_state,
    _ensure_datetime_frame,
    _extract_unit_frame,
    _met_feature_matrix,
    _ridge_cv_fit,
    _ridge_predict,
    _standardize_apply,
    _standardize_fit,
)

__all__ = [
    "JEPAResult",
    "JEPASCMResult",
    "LatentJEPA",
    "fit_latent_jepa",
    "jepa_anomaly_scores",
    "detect_jepa_events",
    "jepa_select_donors",
    "jepa_scm",
]


@dataclass
class JEPAResult:
    """Outputs of a forward pass through :class:`LatentJEPA`."""

    embeddings: pd.DataFrame
    predicted_embeddings: pd.DataFrame
    latent_residuals: pd.DataFrame
    patch_index: pd.DatetimeIndex
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class JEPASCMResult:
    """Causal policy evaluation outputs from JEPA-deweathered synthetic control."""

    synthetic: pd.DataFrame
    weights: pd.Series
    donor_table: pd.DataFrame
    cutoff_date: pd.Timestamp
    att: float
    att_pct: float
    att_hac_se: float
    pre_rmspe: float
    diagnostics: dict[str, Any] = field(default_factory=dict)
    placebo_p_value: float = float("nan")
    att_ci_low: float = float("nan")
    att_ci_high: float = float("nan")
    att_p_value: float = float("nan")


def _encode_spectral_lag_windows(
    Y: np.ndarray, patch_length: int, stride: int
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Encode windows of shape ``(L, M)`` into multi-scale spectral/lag features."""
    n, m_dim = Y.shape
    L, st = max(2, int(patch_length)), max(1, int(stride))
    if n < L:
        raise ValueError(f"Need at least patch_length={L} timestamps, got {n}.")
    t_grid = np.linspace(-1.0, 1.0, L)
    t_denom = float(np.sum(t_grid**2)) or 1.0
    ang = 2.0 * np.pi * np.arange(L, dtype=float) / max(L, 4)
    sin_b, cos_b = np.sin(ang), np.cos(ang)
    starts = list(range(0, n - L + 1, st))
    if starts[-1] != n - L:
        starts.append(n - L)

    feats, bounds = [], []
    for s in starts:
        e = s + L
        seg = Y[s:e]
        col_vec: list[float] = []
        for j in range(m_dim):
            v = seg[:, j]
            fin = np.isfinite(v)
            if not np.any(fin):
                col_vec.extend([0.0] * 9)
                continue
            vf = np.where(fin, v, float(np.nanmean(v)))
            mu = float(np.mean(vf))
            q25, q75 = np.quantile(vf, [0.25, 0.75])
            diffs = np.diff(vf)
            col_vec.extend(
                [
                    mu,
                    float(np.std(vf)),
                    float(q25),
                    float(q75),
                    float(np.dot(t_grid, vf - mu) / t_denom),
                    float(np.sqrt(np.mean(diffs**2))) if diffs.size else 0.0,
                    float(vf[-1] - vf[0]),
                    float(np.mean((vf - mu) * sin_b)),
                    float(np.mean((vf - mu) * cos_b)),
                ]
            )
        if m_dim >= 2:
            m0 = max(float(np.nanmean(seg[:, 0])), 0.0)
            col_vec.extend(
                float(np.log1p(m0) - np.log1p(max(float(np.nanmean(seg[:, j])), 0.0)))
                for j in range(1, m_dim)
            )
        feats.append(np.asarray(col_vec, dtype=float))
        bounds.append((s, e))
    return np.vstack(feats), bounds


def _encode_via_external_embedder(
    Y: np.ndarray, encoder: Any, context_length: int
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Encode target channels via a ChronosEmbedder-compatible ``embed_patches`` interface."""
    n, m_dim = Y.shape
    eff_ctx = min(n, max(16, int(context_length)))
    tail_offset = max(0, n - eff_ctx)
    ch_patches = []
    for j in range(m_dim):
        p_j = np.asarray(encoder.embed_patches(Y[:, j], context_length=eff_ctx), dtype=float)
        if p_j.ndim != 2:
            raise ValueError(f"Expected 2D patch array from embed_patches, got {p_j.shape}.")
        ch_patches.append(p_j)
    min_p = min(p.shape[0] for p in ch_patches)
    bounds = []
    for i in range(min_p):
        s = tail_offset + int(round(i * eff_ctx / min_p))
        e = tail_offset + max(int(round((i + 1) * eff_ctx / min_p)), s - tail_offset + 1)
        bounds.append((min(s, n - 1), min(e, n)))
    return np.mean(np.stack([p[:min_p] for p in ch_patches], axis=0), axis=0), bounds


def _pool_patch_means(X: np.ndarray, bounds: Sequence[tuple[int, int]]) -> np.ndarray:
    return (
        np.empty((len(bounds), 0), dtype=float)
        if X.shape[1] == 0
        else np.vstack([np.mean(X[s:e], axis=0) for s, e in bounds])
    )


def _transition_design(S: np.ndarray, W_p: np.ndarray, C_p: np.ndarray) -> np.ndarray:
    return (
        np.hstack([S[:-1], W_p[:-1], C_p[1:], W_p[1:]])
        if W_p.shape[1] > 0
        else np.hstack([S[:-1], C_p[1:]])
    )


def _mahalanobis_norms(E: np.ndarray, prec: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", E, prec, E), 0.0))


def _flat_centered(mat: np.ndarray) -> np.ndarray:
    return (mat - np.mean(mat, axis=0, keepdims=True)).ravel()


class LatentJEPA:
    """Linear latent state-space model on windowed spectral/lag features (see the module docstring).

    Despite the name, nothing is learned end to end. The "encoder" is a fixed
    feature map followed by PCA, and the "predictor" is a ridge VARX.
    """

    def __init__(
        self,
        *,
        patch_length: int = 6,
        stride: int | None = None,
        latent_dim: int = 8,
        met_degree: int = 2,
        n_harmonics: int = 2,
        alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
        encoder: str | Any = "spectral_lag",
        context_length: int = 2048,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.patch_length = max(2, int(patch_length))
        self.stride = self.patch_length if stride is None else max(1, int(stride))
        self.latent_dim, self.met_degree, self.n_harmonics = (
            max(1, int(latent_dim)),
            max(1, int(met_degree)),
            max(1, int(n_harmonics)),
        )
        self.alphas, self.encoder, self.context_length, self.seed = (
            tuple(float(a) for a in alphas),
            encoder,
            max(16, int(context_length)),
            int(seed),
        )
        e1, e2 = np.empty(0, dtype=float), np.empty((0, 0), dtype=float)
        self._target_cols: list[str] = []
        self._met_cols: list[str] = []
        self._prec: np.ndarray
        self._pca_mu, self._pca_sd, self._pca_proj, self._prec = (
            e1.copy(),
            e1.copy(),
            e2.copy(),
            e2.copy(),
        )
        self._met_stats: tuple[np.ndarray, np.ndarray] = (e1.copy(), e1.copy())
        self._trans_model: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._stat_model: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._n_cal_cols, self._med_raw_norm, self._scale_raw_norm = 0, 0.0, 1.0
        self._cal_basis: dict[str, Any] | None = None
        self.diagnostics_: dict[str, Any] = {}

    def _raw_patches(
        self,
        df_s: pd.DataFrame,
        target_cols: Sequence[str],
        met_cols: Sequence[str],
        *,
        fit_stats: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex, list[tuple[int, int]]]:
        Y = (
            df_s[list(target_cols)]
            .apply(pd.to_numeric, errors="coerce")
            .ffill()
            .bfill()
            .to_numpy(dtype=float)
        )
        if self.encoder == "spectral_lag":
            raw_S, bounds = _encode_spectral_lag_windows(Y, self.patch_length, self.stride)
        elif hasattr(self.encoder, "embed_patches"):
            raw_S, bounds = _encode_via_external_embedder(Y, self.encoder, self.context_length)
        else:
            raise ValueError(
                "`encoder` must be 'spectral_lag' or an object exposing .embed_patches()."
            )
        if met_cols:
            X_met, stats = _met_feature_matrix(
                df_s,
                met_cols,
                degree=self.met_degree,
                fit_stats=None if fit_stats else self._met_stats,
            )
            if fit_stats:
                self._met_stats = stats
        else:
            X_met = np.empty((len(df_s), 0), dtype=float)
        idx_cal = pd.DatetimeIndex(df_s.index)
        if fit_stats or self._cal_basis is None:
            self._cal_basis = _calendar_basis_state(idx_cal, n_harmonics=self.n_harmonics)
        X_cal = _build_calendar_basis(idx_cal, state=self._cal_basis)
        idx_vals = pd.DatetimeIndex(
            [pd.Timestamp(df_s.index[min((s + e - 1) // 2, len(df_s) - 1)]) for s, e in bounds]
        )
        return (
            raw_S,
            _pool_patch_means(X_met, bounds),
            _pool_patch_means(X_cal, bounds),
            idx_vals,
            bounds,
        )

    def _project_fit(self, raw_S: np.ndarray) -> np.ndarray:
        Z, self._pca_mu, self._pca_sd = _standardize_fit(raw_S)
        k = min(self.latent_dim, raw_S.shape[1], max(1, raw_S.shape[0] - 1))
        self._pca_proj = np.linalg.svd(Z, full_matrices=False)[2][:k].T
        return Z @ self._pca_proj

    def _project_apply(self, raw_S: np.ndarray) -> np.ndarray:
        return _standardize_apply(raw_S, self._pca_mu, self._pca_sd) @ self._pca_proj

    def fit(
        self, df: pd.DataFrame, target_cols: str | Sequence[str], met_cols: Sequence[str]
    ) -> LatentJEPA:
        """Fit latent state projection and action-conditioned transition predictor."""
        df_s = _ensure_datetime_frame(df)
        tcols = [target_cols] if isinstance(target_cols, str) else list(target_cols)
        mcols = list(met_cols)
        if not tcols:
            raise ValueError("`target_cols` must be non-empty.")
        for c in [*tcols, *mcols]:
            if c not in df_s.columns:
                raise KeyError(f"Column {c!r} not found in DataFrame.")
        self._target_cols, self._met_cols = tcols, mcols
        raw_S, W_p, C_p, _, _ = self._raw_patches(df_s, tcols, mcols, fit_stats=True)
        S = self._project_fit(raw_S)
        n_p, d_lat = S.shape
        if n_p < 6:
            raise ValueError(
                f"Need at least 6 patches to fit LatentJEPA dynamics, got {n_p}. Use smaller patch_length/stride or a longer series."
            )
        self._n_cal_cols = C_p.shape[1]
        s_coef, s_int, s_mu, s_sd, s_alpha = _ridge_cv_fit(
            np.hstack([C_p, W_p]) if W_p.shape[1] > 0 else C_p, S, alphas=self.alphas
        )
        self._stat_model = (s_coef, s_int, s_mu, s_sd)
        X_trans = _transition_design(S, W_p, C_p)
        t_coef, t_int, t_mu, t_sd, t_alpha = _ridge_cv_fit(X_trans, S[1:], alphas=self.alphas)
        self._trans_model = (t_coef, t_int, t_mu, t_sd)

        S_pred = _ridge_predict(X_trans, t_coef, t_int, t_mu, t_sd)
        E = S[1:] - S_pred
        cov_e = np.atleast_2d(
            np.cov(E, rowvar=False) if d_lat > 1 else np.array([[float(np.var(E))]])
        )
        self._prec = np.linalg.inv(
            0.85 * cov_e
            + (0.15 * max(float(np.mean(np.diag(cov_e))), 1e-6) + 1e-5) * np.eye(d_lat, dtype=float)
        )
        raw_norms = _mahalanobis_norms(E, self._prec)
        med = float(np.median(raw_norms))
        self._med_raw_norm, self._scale_raw_norm = (
            med,
            max(1.4826 * float(np.median(np.abs(raw_norms - med))), float(np.std(raw_norms)), 1e-6),
        )
        audit = (
            counterfactual_separability_audit(
                S[1:, 0],
                S_pred[:, 0],
                W_p[1:],
                folds=_blocked_folds(len(S) - 1, n_splits=3),
                nonlinear=False,
                n_boot=0,
                seed=self.seed,
            )
            if W_p.shape[1] > 0 and len(S) >= 12
            else {}
        )
        sst = float(np.sum(np.var(S[1:], axis=0)))
        sse = float(np.sum(np.mean(E**2, axis=0)))
        self.diagnostics_ = {
            "n_patches": int(n_p),
            "latent_dim": int(d_lat),
            "static_alpha": float(s_alpha),
            "transition_alpha": float(t_alpha),
            "latent_r2": float(1.0 - sse / sst) if sst > 1e-12 else 0.0,
            "latent_rc_score": float(audit.get("rc_score_linear", float("nan"))),
            "latent_rho_lb": float(audit.get("interaction_rho_lb_raw", float("nan"))),
        }
        return self

    def _require_fitted(
        self,
    ) -> tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ]:
        if self._trans_model is None or self._stat_model is None:
            raise RuntimeError("LatentJEPA must be fitted via .fit() before prediction.")
        return self._trans_model, self._stat_model

    def predict_latents(self, df: pd.DataFrame) -> JEPAResult:
        """Compute observed patches, action-conditioned latent predictions, and innovations."""
        t_mod, s_mod = self._require_fitted()
        raw_S, W_p, C_p, p_idx, bounds = self._raw_patches(
            _ensure_datetime_frame(df), self._target_cols, self._met_cols, fit_stats=False
        )
        S = self._project_apply(raw_S)
        S_pred = np.empty_like(S)
        S_pred[0] = _ridge_predict(
            np.hstack([C_p[:1], W_p[:1]]) if W_p.shape[1] > 0 else C_p[:1], *s_mod
        )[0]
        if len(S) > 1:
            S_pred[1:] = _ridge_predict(_transition_design(S, W_p, C_p), *t_mod)
        cols = [f"z_{i}" for i in range(S.shape[1])]
        return JEPAResult(
            embeddings=pd.DataFrame(S, index=p_idx, columns=cols),
            predicted_embeddings=pd.DataFrame(S_pred, index=p_idx, columns=cols),
            latent_residuals=pd.DataFrame(S - S_pred, index=p_idx, columns=cols),
            patch_index=p_idx,
            diagnostics={**self.diagnostics_, "bounds": bounds},
        )

    def anomaly_scores(self, df: pd.DataFrame) -> pd.Series:
        """Return per-timestamp whitened AC-JEPA innovation z-scores aligned to ``df.index``."""
        df_s = _ensure_datetime_frame(df)
        res = self.predict_latents(df_s)
        raw_norms = _mahalanobis_norms(res.latent_residuals.to_numpy(dtype=float), self._prec)
        if len(raw_norms) > 0:
            raw_norms[0] = min(raw_norms[0], self._med_raw_norm)
        z_patch = np.maximum(0.0, (raw_norms - self._med_raw_norm) / self._scale_raw_norm)
        acc, cnt = np.zeros(len(df_s), dtype=float), np.zeros(len(df_s), dtype=float)
        for p, (s, e) in enumerate(res.diagnostics["bounds"]):
            acc[s:e] = np.maximum(acc[s:e], z_patch[p])
            cnt[s:e] += 1.0
        ser = (
            pd.Series(np.where(cnt > 0.0, acc, np.nan), index=df_s.index, name="jepa_anomaly_score")
            .ffill()
            .bfill()
            .fillna(0.0)
        )
        return (
            pd.Series(ser.to_numpy(dtype=float), index=df.index, name="jepa_anomaly_score")
            if not isinstance(df.index, pd.DatetimeIndex)
            else ser.reindex(df.index)
        )

    def deweathered_state_summary(self, df: pd.DataFrame) -> np.ndarray:
        """Project out estimated meteorological action effects from patch embeddings."""
        _, (s_coef, _, s_mu, s_sd) = self._require_fitted()
        raw_S, W_p, _, _, _ = self._raw_patches(
            _ensure_datetime_frame(df), self._target_cols, self._met_cols, fit_stats=False
        )
        S = self._project_apply(raw_S)
        if W_p.shape[1] == 0 or self._met_stats[0].size == 0:
            return S
        met_effect = (
            _standardize_apply(W_p, s_mu[self._n_cal_cols :], s_sd[self._n_cal_cols :])
            @ s_coef[self._n_cal_cols :]
        )
        return S - (met_effect - np.mean(met_effect, axis=0, keepdims=True))


def fit_latent_jepa(
    df: pd.DataFrame, target_cols: str | Sequence[str], met_cols: Sequence[str], **kwargs: Any
) -> LatentJEPA:
    """Convenience wrapper fitting a :class:`LatentJEPA` model."""
    return LatentJEPA(**kwargs).fit(df, target_cols, met_cols)


def jepa_anomaly_scores(
    df: pd.DataFrame,
    target_cols: str | Sequence[str],
    met_cols: Sequence[str],
    *,
    jepa: LatentJEPA | None = None,
    **kwargs: Any,
) -> pd.Series:
    """Compute AC-JEPA meteorology-invariant anomaly scores for ``df``."""
    return (
        jepa if jepa is not None else fit_latent_jepa(df, target_cols, met_cols, **kwargs)
    ).anomaly_scores(df)


def detect_jepa_events(
    df: pd.DataFrame,
    target_cols: str | Sequence[str],
    met_cols: Sequence[str],
    *,
    threshold: float = 3.0,
    min_length: int = 1,
    jepa: LatentJEPA | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Detect consecutive deweathered anomaly episodes from AC-JEPA innovations."""
    score = jepa_anomaly_scores(df, target_cols, met_cols, jepa=jepa, **kwargs)
    arr = score.to_numpy(dtype=float)
    idx = (
        score.index
        if isinstance(score.index, pd.DatetimeIndex)
        else pd.to_datetime(_ensure_datetime_frame(df).index)
    )
    events = _intervals_from_mask(
        pd.DatetimeIndex(idx), (arr > float(threshold)) & np.isfinite(arr), arr
    )
    return events if events.empty else events[events["n"] >= int(min_length)].reset_index(drop=True)


def _prepare_panel(
    df: pd.DataFrame,
    date_col: str,
    unit_col: str,
    outcome_col: str,
    cutoff_date: str | pd.Timestamp,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    for name, col in (("date_col", date_col), ("unit_col", unit_col), ("outcome_col", outcome_col)):
        if col not in df.columns:
            raise KeyError(f"`{name}` {col!r} not found in DataFrame.")
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col])
    return work, _align_timestamp(cutoff_date, work[date_col])


def jepa_select_donors(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    unit_col: str = "ID",
    outcome_col: str = "value",
    met_cols: Sequence[str],
    treated_unit: str,
    cutoff_date: str | pd.Timestamp,
    donors: Sequence[str] | None = None,
    patch_length: int = 6,
    stride: int | None = None,
    latent_dim: int = 6,
    met_degree: int = 2,
    top_k: int | None = None,
    min_similarity: float | None = None,
    return_weights: bool = True,
    l2_penalty: float = 0.05,
) -> pd.DataFrame:
    """Select synthetic-control donors by pre-cutoff deweathered JEPA latent dynamics."""
    if top_k is not None and int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    work, cutoff_ts = _prepare_panel(df, date_col, unit_col, outcome_col, cutoff_date)
    pre = work.loc[work[date_col] < cutoff_ts].copy()
    if pre.empty:
        raise ValueError("No pre-cutoff observations available before `cutoff_date`.")
    units_all = [str(u) for u in pre[unit_col].unique()]
    if treated_unit not in units_all:
        raise ValueError(f"Treated unit {treated_unit!r} absent in pre-cutoff period.")
    donor_list = (
        [u for u in units_all if u != treated_unit]
        if donors is None
        else [str(u) for u in donors if str(u) in units_all and str(u) != treated_unit]
    )
    if not donor_list:
        raise ValueError("No valid candidate donors available in pre-cutoff period.")

    st, mcols = (
        patch_length if stride is None else max(1, int(stride)),
        [c for c in met_cols if c in pre.columns],
    )
    raw_map, w_map, c_map, times_map, obs_map = {}, {}, {}, {}, {}
    for u in [treated_unit, *donor_list]:
        sub = _extract_unit_frame(pre, unit_col, u, date_col)
        y_u = pd.to_numeric(sub[outcome_col], errors="coerce").ffill().bfill()
        if len(y_u) < max(patch_length * 4, patch_length + 4):
            continue
        raw_s, bounds = _encode_spectral_lag_windows(
            y_u.to_numpy(dtype=float)[:, None], patch_length, st
        )
        raw_map[u] = raw_s
        w_map[u] = _pool_patch_means(_met_feature_matrix(sub, mcols, degree=met_degree)[0], bounds)
        c_map[u] = _pool_patch_means(
            _build_calendar_basis(pd.DatetimeIndex(sub.index), n_harmonics=2), bounds
        )
        times_map[u], obs_map[u] = pd.DatetimeIndex([sub.index[e - 1] for _, e in bounds]), y_u
    if treated_unit not in raw_map:
        raise ValueError(f"Treated unit {treated_unit!r} has too few pre-cutoff observations.")

    pooled = np.vstack(list(raw_map.values()))
    Z_pool, p_mu, p_sd = _standardize_fit(pooled)
    proj = np.linalg.svd(Z_pool, full_matrices=False)[2][
        : min(int(latent_dim), pooled.shape[1], max(1, pooled.shape[0] - 1))
    ].T
    deweathered: dict[str, np.ndarray] = {}
    for u, raw_s in raw_map.items():
        S_u, W_u, C_u = _standardize_apply(raw_s, p_mu, p_sd) @ proj, w_map[u], c_map[u]
        if W_u.shape[1] > 0 and len(S_u) >= 6:
            X_st = np.hstack([C_u, W_u])
            coef, *_ = _ridge_cv_fit(X_st, S_u, alphas=(0.1, 1.0, 10.0, 50.0))
            met_part = _standardize_fit(X_st)[0][:, C_u.shape[1] :] @ coef[C_u.shape[1] :]
            S_u = S_u - (met_part - np.mean(met_part, axis=0, keepdims=True))
        deweathered[u] = S_u

    valid_donors = [d for d in donor_list if d in deweathered]
    if not valid_donors:
        raise ValueError("No candidate donors have sufficient pre-cutoff patches.")
    min_len = min(len(deweathered[u]) for u in [treated_unit, *valid_donors])
    t_mat, t_times, t_obs = (
        deweathered[treated_unit],
        times_map[treated_unit],
        obs_map[treated_unit],
    )
    t_fb, t_norm_fb = (
        _flat_centered(t_mat[-min_len:]),
        float(np.linalg.norm(_flat_centered(t_mat[-min_len:]))),
    )

    scored: list[tuple[str, float, float]] = []
    for d in valid_donors:
        common_pt = t_times.intersection(times_map[d])
        if len(common_pt) >= 3:
            tv, dv = (
                _flat_centered(t_mat[t_times.get_indexer(common_pt)]),
                _flat_centered(deweathered[d][times_map[d].get_indexer(common_pt)]),
            )
            denom = float(np.linalg.norm(tv)) * float(np.linalg.norm(dv))
            sim = float(np.dot(tv, dv) / denom) if denom > 0.0 else 0.0
        else:
            dv = _flat_centered(deweathered[d][-min_len:])
            denom = t_norm_fb * float(np.linalg.norm(dv))
            sim = float(np.dot(t_fb, dv) / denom) if denom > 0.0 else 0.0
        common_idx = t_obs.index.intersection(obs_map[d].index)
        if len(common_idx) >= 5:
            a_raw, b_raw = (
                t_obs.loc[common_idx].to_numpy(dtype=float),
                obs_map[d].loc[common_idx].to_numpy(dtype=float),
            )
            raw_sim = (
                float(np.corrcoef(a_raw, b_raw)[0, 1])
                if float(np.std(a_raw)) > 1e-12 and float(np.std(b_raw)) > 1e-12
                else 0.0
            )
        else:
            raw_sim = float("nan")
        scored.append((d, sim, raw_sim))

    scored.sort(key=lambda r: (-r[1], r[0]))
    rows, selected_units = [], []
    for rank, (unit, sim, raw_sim) in enumerate(scored, start=1):
        sel = (min_similarity is None or sim >= float(min_similarity)) and (
            top_k is None or rank <= int(top_k)
        )
        if sel:
            selected_units.append(unit)
        rows.append(
            {
                "unit": unit,
                "similarity": sim,
                "raw_similarity": raw_sim,
                "rank": rank,
                "selected": sel,
                "weight": 0.0,
            }
        )

    out_df = pd.DataFrame(rows)
    if return_weights and selected_units:
        common_all = t_times
        for u in selected_units:
            common_all = common_all.intersection(times_map[u])
        if len(common_all) >= 3:
            t_vec = _flat_centered(t_mat[t_times.get_indexer(common_all)])
            X_mat = np.column_stack(
                [
                    _flat_centered(deweathered[u][times_map[u].get_indexer(common_all)])
                    for u in selected_units
                ]
            )
        else:
            sel_min = min(len(deweathered[u]) for u in [treated_unit, *selected_units])
            t_vec, X_mat = (
                _flat_centered(t_mat[-sel_min:]),
                np.column_stack(
                    [_flat_centered(deweathered[u][-sel_min:]) for u in selected_units]
                ),
            )
        w_map_sol = dict(
            zip(
                selected_units,
                solve_simplex_weights_fast(X_mat, t_vec, l2_penalty=float(l2_penalty)),
                strict=True,
            )
        )
        out_df["weight"] = out_df["unit"].map(lambda u: float(w_map_sol.get(u, 0.0)))
    return out_df


def jepa_scm(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    unit_col: str = "ID",
    outcome_col: str = "value",
    met_cols: Sequence[str],
    treated_unit: str,
    cutoff_date: str | pd.Timestamp,
    donors: Sequence[str] | None = None,
    patch_length: int = 6,
    stride: int | None = None,
    latent_dim: int = 6,
    met_head: str = "gam",
    n_knots: int = 6,
    top_k: int | None = None,
    min_similarity: float | None = None,
    l2_penalty: float = 0.05,
    weights: str = "outcome",
    placebo: bool = True,
    inference: str = "conformal",
    ci_level: float = 0.95,
    conformal_grid_points: int = 31,
) -> JEPASCMResult:
    """Synthetic control on de-weathered outcomes, with donors ranked by latent similarity.

    1. :func:`jepa_select_donors` ranks the candidates by the similarity of
       their pre-cutoff latent dynamics. ``top_k`` and ``min_similarity``
       choose which candidates go forward.
    2. Each unit's outcome is de-weathered by a calendar and met ridge fit on
       its own observed pre-cutoff hours, so the treatment cannot leak into the
       met coefficients.
    3. ``weights="outcome"`` (the default) fits the simplex weights, with an
       intercept, to the treated unit's de-weathered pre-cutoff outcome. This
       is the demeaned synthetic control (Doudchenko & Imbens 2016; Ferman &
       Pinto 2021). The post-cutoff gap in this outcome is the effect, so it is
       also the series whose pre-cutoff fit the weights should minimise.
       ``l2_penalty`` is relative to the donors' mean squared norm.

       ``weights="latent"`` keeps the weights fitted to the standardised
       latent features in step 1, the former behaviour. Those features carry
       no outcome units or amplitudes, so they need not give the best
       pre-cutoff fit of the outcome.

    Missing outcome hours stay missing and drop out of the fit and the effect.
    Filling them forward would turn a post-cutoff gap into a constant run that
    counts toward the ATT.

    Inference. The ATT is ``mean_post(u) - mean_pre(u)``, where ``u`` is the
    unshifted gap, since the level shift is itself a pre-cutoff mean.

    * ``att_hac_se`` combines the HAC standard errors of both means, with
      the Andrews bandwidth to follow strong serial dependence. It still
      treats the weights and the de-weathering as known. Under the null, on
      a synthetic panel whose gap is AR(1) with phi = 0.9, its nominal 95%
      interval covered 80% of 30 replicates. The former post-only
      Newey-West error covered 50%.
    * ``inference="conformal"`` (the default) also runs the refitting
      conformal inference of Chernozhukov, Wuethrich and Zhu (2021). It
      refits the whole pipeline under each null effect on a grid, and
      inverts circular-permutation tests into ``att_ci_low``,
      ``att_ci_high`` and ``att_p_value``. On the same panel it covered
      87%. It costs about ``conformal_grid_points`` extra fits.
      ``inference="hac"`` skips it.

    With
    ``placebo=True`` and ``weights="outcome"``, each selected donor is also run
    as if it had been treated, with the other selected donors as its pool.
    ``placebo_p_value`` is the rank of the treated unit's post/pre RMSPE ratio
    among those runs (Abadie, Diamond & Hainmueller 2010), and
    ``diagnostics["placebo"]`` holds the table. It is a permutation p-value,
    so it cannot fall below ``1 / (n_placebos + 1)``.
    """
    if weights not in ("outcome", "latent"):
        raise ValueError(f"weights must be 'outcome' or 'latent', got {weights!r}")
    if inference not in ("conformal", "hac"):
        raise ValueError(f"inference must be 'conformal' or 'hac', got {inference!r}")
    donor_tbl = jepa_select_donors(
        df,
        date_col=date_col,
        unit_col=unit_col,
        outcome_col=outcome_col,
        met_cols=met_cols,
        treated_unit=treated_unit,
        cutoff_date=cutoff_date,
        donors=donors,
        patch_length=patch_length,
        stride=stride,
        latent_dim=latent_dim,
        top_k=top_k,
        min_similarity=min_similarity,
        return_weights=True,
        l2_penalty=l2_penalty,
    ).copy()
    work, cutoff_ts = _prepare_panel(df, date_col, unit_col, outcome_col, cutoff_date)
    selected_rows = donor_tbl.loc[donor_tbl["selected"].astype(bool)]
    if selected_rows.empty:
        max_sim = float(donor_tbl["similarity"].max()) if not donor_tbl.empty else float("nan")
        raise ValueError(
            f"No candidate donors satisfy min_similarity={min_similarity!r} "
            f"(highest similarity is {max_sim:.3f})."
        )
    if weights == "latent":
        active = selected_rows.loc[selected_rows["weight"] > 1e-8]
        if active.empty:
            active = selected_rows
    else:
        active = selected_rows
    sel_donors = active["unit"].astype(str).tolist()
    latent_w: npt.NDArray[np.float64] = active["weight"].to_numpy(dtype=float)
    latent_w = (
        latent_w / float(np.sum(latent_w))
        if float(np.sum(latent_w)) > 0.0
        else np.full(len(sel_donors), 1.0 / len(sel_donors))
    )
    mcols = [c for c in met_cols if c in work.columns]

    def _deweather_unit(unit_id: str) -> tuple[pd.Series, pd.Series]:
        sub = _extract_unit_frame(work, unit_col, unit_id, date_col)
        idx_u = pd.DatetimeIndex(sub.index)
        y_u = pd.to_numeric(sub[outcome_col], errors="coerce").to_numpy(dtype=float)
        fit_m = np.asarray(idx_u < cutoff_ts, dtype=bool) & np.isfinite(y_u)
        if not mcols or int(fit_m.sum()) < 10:
            ser = pd.Series(y_u, index=idx_u, name=unit_id)
            return ser, ser
        C_full = _build_calendar_basis(idx_u, n_harmonics=2)
        M_pre, met_state = _build_met_design(
            sub.iloc[fit_m], mcols, met_head=met_head, degree=1, n_knots=n_knots
        )
        coef, _, x_mu, x_sd, _ = _ridge_cv_fit(
            np.hstack([C_full[fit_m], M_pre]), y_u[fit_m], alphas=(0.1, 1.0, 10.0, 50.0)
        )
        M_full, _ = _build_met_design(sub, mcols, state=met_state)
        y_dew = (
            y_u
            - _standardize_apply(np.hstack([C_full, M_full]), x_mu, x_sd)[:, C_full.shape[1] :]
            @ coef[C_full.shape[1] :, 0]
        )
        return pd.Series(y_u, index=idx_u, name=unit_id), pd.Series(
            y_dew, index=idx_u, name=unit_id
        )

    obs_tr, dew_tr = _deweather_unit(treated_unit)
    dew_donors = {d: _deweather_unit(d)[1] for d in sel_donors}
    common_idx = dew_tr.index
    for d_ser in dew_donors.values():
        common_idx = common_idx.intersection(d_ser.index)
    common_idx = common_idx.sort_values()
    panel = pd.DataFrame(
        {
            treated_unit: dew_tr.reindex(common_idx).to_numpy(dtype=float),
            **{d: dew_donors[d].reindex(common_idx).to_numpy(dtype=float) for d in sel_donors},
        },
        index=common_idx,
    )
    obs_tr_al = obs_tr.reindex(common_idx).to_numpy(dtype=float)
    pre_mask = np.asarray(pd.DatetimeIndex(common_idx) < cutoff_ts, dtype=bool)
    post_mask = ~pre_mask

    def _fit(target_u: str, pool: list[str], w_fixed: np.ndarray | None = None) -> dict[str, Any]:
        y = panel[target_u].to_numpy(dtype=float)
        X = panel[pool].to_numpy(dtype=float)
        ok_pre = pre_mask & np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        if int(ok_pre.sum()) < 3:
            raise ValueError(
                "No aligned pre-cutoff timestamps with the treated unit and every selected donor observed."
            )
        if w_fixed is not None:
            w = w_fixed
        elif len(pool) == 1:
            w = np.ones(1, dtype=float)
        else:
            Xc = X[ok_pre] - X[ok_pre].mean(axis=0, keepdims=True)
            yc = y[ok_pre] - float(y[ok_pre].mean())
            lam = float(l2_penalty) * float(np.mean(np.sum(Xc**2, axis=0)))
            w = solve_simplex_weights_fast(Xc, yc, l2_penalty=lam)
        synth_raw = X @ w
        shift = float(np.mean(y[ok_pre] - synth_raw[ok_pre]))
        synth = synth_raw + shift
        effect = y - synth
        ok_post = post_mask & np.isfinite(effect)
        pre_rmspe = float(np.sqrt(np.mean(effect[ok_pre] ** 2)))
        post_rmspe = (
            float(np.sqrt(np.mean(effect[ok_post] ** 2))) if ok_post.any() else float("nan")
        )
        return {
            "w": w,
            "y": y,
            "synth": synth,
            "effect": effect,
            "shift": shift,
            "ok_post": ok_post,
            "pre_rmspe": pre_rmspe,
            "post_rmspe": post_rmspe,
            "n_fit": int(ok_pre.sum()),
        }

    fit = _fit(treated_unit, sel_donors, latent_w if weights == "latent" else None)
    w_vec, synth, effect, ok_post = fit["w"], fit["synth"], fit["effect"], fit["ok_post"]
    if np.any(ok_post):
        post_eff = effect[ok_post]
        att = float(np.mean(post_eff))
        att_pct = float(100.0 * att / max(abs(float(np.mean(synth[ok_post]))), 1e-12))
        pre_eff = effect[pre_mask & np.isfinite(effect)]
        hac_se = (
            float(
                np.hypot(
                    newey_west_se_mean(post_eff, bandwidth="andrews")[0],
                    newey_west_se_mean(pre_eff, bandwidth="andrews")[0],
                )
            )
            if int(ok_post.sum()) >= 4 and len(pre_eff) >= 4
            else float("nan")
        )
    else:
        att = att_pct = hac_se = float("nan")

    placebo_p, placebo_tbl = float("nan"), None
    if placebo and weights == "outcome" and len(sel_donors) >= 2 and np.any(ok_post):
        rows = []
        for d in sel_donors:
            try:
                pf = _fit(d, [u for u in sel_donors if u != d])
            except ValueError:
                continue
            rows.append(
                {
                    "unit": d,
                    "pre_rmspe": pf["pre_rmspe"],
                    "post_rmspe": pf["post_rmspe"],
                    "ratio": pf["post_rmspe"] / max(pf["pre_rmspe"], 1e-12),
                    "att": float(np.mean(pf["effect"][pf["ok_post"]]))
                    if pf["ok_post"].any()
                    else float("nan"),
                }
            )
        placebo_tbl = pd.DataFrame(rows)
        ratios = placebo_tbl["ratio"].to_numpy(dtype=float) if rows else np.empty(0)
        ratios = ratios[np.isfinite(ratios)]
        if ratios.size:
            r_tr = fit["post_rmspe"] / max(fit["pre_rmspe"], 1e-12)
            placebo_p = float((1 + np.sum(ratios >= r_tr)) / (1 + ratios.size))

    ci_low = ci_high = ci_p = float("nan")
    if inference == "conformal" and np.any(ok_post):
        from ..causal.inference import conformal_inference

        conf = conformal_inference(
            df,
            date_col=date_col,
            unit_col=unit_col,
            outcome_col=outcome_col,
            treated_unit=treated_unit,
            cutoff_date=str(cutoff_ts),
            donors=None if donors is None else [str(d) for d in donors],
            scm_backend="jepa",
            ci_level=float(ci_level),
            grid_points=int(conformal_grid_points),
            met_cols=list(met_cols),
            patch_length=patch_length,
            stride=stride,
            latent_dim=latent_dim,
            met_head=met_head,
            n_knots=n_knots,
            top_k=top_k,
            min_similarity=min_similarity,
            l2_penalty=l2_penalty,
            weights=weights,
            placebo=False,
            inference="hac",
        )
        ci_low, ci_high, ci_p = float(conf["low"]), float(conf["high"]), float(conf["p_value"])

    final_w = dict(zip(sel_donors, (float(v) for v in w_vec), strict=True))
    donor_tbl["latent_weight"] = donor_tbl["weight"].astype(float)
    donor_tbl["weight"] = donor_tbl["unit"].astype(str).map(lambda u: final_w.get(u, 0.0))
    return JEPASCMResult(
        synthetic=pd.DataFrame(
            {
                "observed": obs_tr_al,
                "deweathered": fit["y"],
                "synthetic": synth,
                "effect": effect,
            },
            index=common_idx,
        ),
        weights=pd.Series(w_vec, index=sel_donors, name="weight"),
        donor_table=donor_tbl,
        cutoff_date=cutoff_ts,
        att=att,
        att_pct=att_pct,
        att_hac_se=hac_se if np.isfinite(hac_se) else float("nan"),
        pre_rmspe=fit["pre_rmspe"],
        diagnostics={
            "n_pre": int(pre_mask.sum()),
            "n_post": int(post_mask.sum()),
            "n_pre_fit": fit["n_fit"],
            "n_post_missing": int(post_mask.sum() - ok_post.sum()),
            "n_donors_selected": len(sel_donors),
            "met_head": met_head,
            "weights": weights,
            "pre_level_alignment": fit["shift"],
            "placebo": placebo_tbl,
            "inference": inference,
        },
        placebo_p_value=placebo_p,
        att_ci_low=ci_low,
        att_ci_high=ci_high,
        att_p_value=ci_p,
    )
