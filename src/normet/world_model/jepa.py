"""Linear latent state-space model of windowed spectral/lag features ("AC-JEPA").

The name follows the joint-embedding predictive idea, without an end-to-end
neural encoder:

1. Each window of ``patch_length`` hours is summarised by fixed spectral and
   lag statistics: mean, sd, quartiles, slope, RMS of the first difference,
   end-minus-start, and one harmonic (plus log ratios for multi-species inputs).
2. Summaries are standardised and projected onto principal components (``S``).
3. A static model ridge-regresses ``S_p`` on calendar and met terms.
4. A transition model ridge-regresses ``S_p`` on ``[S_{p-1}, W_{p-1}, C_p, W_p]`` (VARX).
5. Anomaly scores are shrinkage-covariance Mahalanobis norms of innovations.

Panel donor-selection and synthetic-control estimators (:func:`jepa_select_donors`,
:func:`jepa_scm`, :class:`JEPASCMResult`) live in :mod:`normet.causal.latent_scm`
and are re-exported here for backwards compatibility.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..analysis.diagnostics import counterfactual_separability_audit
from ..analysis.events import _intervals_from_mask
from ..utils._config import DEFAULT_SEED
from ._common import (
    _blocked_folds,
    _build_calendar_basis,
    _calendar_basis_state,
    _encode_spectral_lag_windows,
    _ensure_datetime_frame,
    _met_feature_matrix,
    _pool_patch_means,
    _ridge_cv_fit,
    _ridge_predict,
    _standardize_apply,
    _standardize_fit,
)

if TYPE_CHECKING:
    from ..causal.latent_scm import JEPASCMResult, jepa_scm, jepa_select_donors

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


def _transition_design(S: np.ndarray, W_p: np.ndarray, C_p: np.ndarray) -> np.ndarray:
    return (
        np.hstack([S[:-1], W_p[:-1], C_p[1:], W_p[1:]])
        if W_p.shape[1] > 0
        else np.hstack([S[:-1], C_p[1:]])
    )


def _mahalanobis_norms(E: np.ndarray, prec: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", E, prec, E), 0.0))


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
        """Return per-timestamp whitened AC-JEPA innovation z-scores aligned to ``df``'s rows."""
        stamps = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.to_datetime(df["date"])
        order = np.argsort(pd.DatetimeIndex(stamps).to_numpy(), kind="stable")
        df_s = _ensure_datetime_frame(df.iloc[order])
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
        out = np.empty(len(df), dtype=float)
        out[order] = ser.to_numpy(dtype=float)
        return pd.Series(out, index=df.index, name="jepa_anomaly_score")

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
    df_s = _ensure_datetime_frame(df)  # episodes are runs of consecutive times
    score = jepa_anomaly_scores(df_s, target_cols, met_cols, jepa=jepa, **kwargs)
    arr = score.to_numpy(dtype=float)
    events = _intervals_from_mask(
        pd.DatetimeIndex(score.index), (arr > float(threshold)) & np.isfinite(arr), arr
    )
    return events if events.empty else events[events["n"] >= int(min_length)].reset_index(drop=True)


_CAUSAL_COMPAT = frozenset({"JEPASCMResult", "jepa_scm", "jepa_select_donors"})


def __getattr__(name: str) -> Any:
    if name in _CAUSAL_COMPAT:
        from ..causal import latent_scm

        val = getattr(latent_scm, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
