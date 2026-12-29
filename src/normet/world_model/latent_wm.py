"""Separable latent atmospheric world model for counterfactual de-weathering."""

from __future__ import annotations

import gzip
import json
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from ..core.exceptions import ConfigError
from ..core.met_coords import _DIRECTIONS, support_audit
from ..core.separability import counterfactual_separability_audit
from ..utils._config import DEFAULT_SEED
from ._common import (
    _align_timestamp,
    _build_calendar_basis,
    _build_fold_projector,
    _build_met_design,
    _calendar_basis_groups,
    _calendar_basis_state,
    _calendar_basis_width,
    _day_interleaved_folds,
    _ensure_datetime_frame,
    _fast_oof_separability_proj,
    _FoldProjector,
    _inv_shifted_power_checked,
    _ridge_cv_fit,
    _ridge_fit,
    _ridge_predict,
    _shifted_power,
    _standardize_apply,
    _standardize_fit,
)

__all__ = [
    "WorldModelConfig",
    "WorldModelNormaliseResult",
    "TrajectoryRolloutResult",
    "SeparableWorldModel",
    "fit_world_model",
]

_ARRAY_FIELDS: tuple[tuple[str, str], ...] = (
    ("bg_offset", "_bg_offset"),
    ("gammas", "_gammas"),
    ("z_mu", "_z_mu"),
    ("z_sd", "_z_sd"),
    ("W", "_W"),
    ("W_inv", "_W_inv"),
    ("coef_cal", "_coef_cal"),
    ("coef_met", "_coef_met"),
    ("intercept", "_intercept"),
    ("x_mu", "_x_mu"),
    ("x_sd", "_x_sd"),
    ("phi", "_phi"),
    ("train_resid_centered", "_train_resid_centered"),
    ("train_shortfall", "_train_shortfall"),
)


@dataclass
class WorldModelConfig:
    """Configuration for :class:`SeparableWorldModel`."""

    backend: str = "separable"
    met_head: str = "gam"
    n_knots: int = 6
    met_degree: int = 1
    met_interactions: bool | str = "auto"
    met_season: str = "auto"
    n_harmonics: int = 2
    coordinate_order: str = "auto"
    lambda_rc: float = 1.0
    lambda_het: float = 2.0
    lambda_reg: float = 0.05
    ar_persistence: bool = True
    carryover_min_phi: float = 0.15
    alphas: tuple[float, ...] = (0.5, 2.0, 10.0, 50.0, 200.0)
    fixed_gamma: float | None = None
    background: float | str | Mapping[str, float | str] | None = None
    bg_quantile: float = 0.05
    learn_mixing: bool = True
    torch_epochs: int = 250
    torch_lr: float = 2e-2
    torch_hidden: int = 32
    device: str = "auto"
    seed: int = DEFAULT_SEED


_FRAME_PARTS = ("observed", "normalised", "factual", "paired")
_QUANTILE_COLUMN = re.compile(r"(paired_)?q\d+")


@dataclass
class WorldModelNormaliseResult:
    """De-weathered outputs and counterfactual separability certificates."""

    df: pd.DataFrame
    species: list[str]
    latent_audit: dict[str, Any]
    raw_audit: dict[str, Any]
    separability_gain: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def integration(self) -> dict[str, Any]:
        """Report the effective node or draw count, independent of the requested method."""
        quadrature = self.metadata["method"] == "exact"
        return {
            "route": "world_quadrature" if quadrature else "monte_carlo",
            "n_quad" if quadrature else "n_samples": self.metadata["n_samples"],
            "paired": self.metadata["paired"],
        }

    def to_normet_frame(self, species: str | Sequence[str] | None = None) -> pd.DataFrame:
        """Return the ``observed/normalised/factual`` frame, with ``paired`` if computed (prefixed for several species)."""
        selected = (
            list(self.species)
            if species is None
            else ([species] if isinstance(species, str) else [str(s) for s in species])
        )
        missing = [s for s in selected if s not in self.species]
        if missing:
            raise KeyError(f"Species {missing} not found in {self.species}.")
        if len(selected) == 1:
            single = self._one_species_frame(selected[0])
            if "method" in self.metadata:
                single.attrs["normalise_integration"] = self.integration
            return single
        out = pd.DataFrame(index=self.df.index)
        for sp in selected:
            for c in [
                *(f"{sp}_{p}" for p in _FRAME_PARTS if f"{sp}_{p}" in self.df.columns),
                *(
                    c
                    for c in self.df.columns
                    if c.startswith(f"{sp}_") and _QUANTILE_COLUMN.fullmatch(c[len(sp) + 1 :])
                ),
            ]:
                out[c] = self.df[c]
        if "method" in self.metadata:
            out.attrs["normalise_integration"] = self.integration
        return out

    def _one_species_frame(self, sp: str) -> pd.DataFrame:
        if len(self.species) == 1 and "normalised" in self.df.columns:
            cols = [c for c in _FRAME_PARTS if c in self.df.columns]
            return self.df[
                [*cols, *(c for c in self.df.columns if _QUANTILE_COLUMN.fullmatch(c))]
            ].copy()
        out = pd.DataFrame(
            {p: self.df[f"{sp}_{p}"] for p in _FRAME_PARTS if f"{sp}_{p}" in self.df.columns},
            index=self.df.index,
        )
        for c in self.df.columns:
            if c.startswith(f"{sp}_") and _QUANTILE_COLUMN.fullmatch(c[len(sp) + 1 :]):
                out[c[len(sp) + 1 :]] = self.df[c]
        return out


@dataclass
class TrajectoryRolloutResult:
    """Outputs of a trajectory-level What-If counterfactual rollout."""

    start: pd.Timestamp
    end: pd.Timestamp
    species: list[str]
    actual: pd.DataFrame
    counterfactual: pd.DataFrame
    difference: pd.DataFrame
    latent_disturbance: pd.DataFrame
    separability_certificate: dict[str, Any]
    summary_metrics: dict[str, Any] = field(default_factory=dict)
    counterfactual_p10: pd.DataFrame | None = None
    counterfactual_p90: pd.DataFrame | None = None


def _lu_matrix(theta: np.ndarray, m_dim: int) -> np.ndarray:
    """Build invertible unit-determinant ``W = L @ U`` from ``M*(M-1)`` params."""
    L, U, k = np.eye(m_dim, dtype=float), np.eye(m_dim, dtype=float), 0
    for i in range(1, m_dim):
        for j in range(i):
            L[i, j], k = float(theta[k]), k + 1
    for i in range(m_dim):
        for j in range(i + 1, m_dim):
            U[i, j], k = float(theta[k]), k + 1
    return L @ U


def _met_state_serde(state: dict[str, Any], *, encode: bool) -> dict[str, Any]:
    out: dict[str, Any] = {"met_head": str(state.get("met_head", "gam"))}
    if "degree" in state:
        out["degree"] = int(state["degree"])
    if "stats" in state:
        mu, sd = state["stats"]
        a_mu, a_sd = np.asarray(mu, dtype=float), np.asarray(sd, dtype=float)
        out["stats"] = [a_mu.tolist(), a_sd.tolist()] if encode else (a_mu, a_sd)
    if "gam_state" in state:
        gs = state["gam_state"]
        a_mu, a_sd = np.asarray(gs["mu"], dtype=float), np.asarray(gs["sd"], dtype=float)
        ks = [np.asarray(k, dtype=float) for k in gs["knots"]]
        out["gam_state"] = (
            {"mu": a_mu.tolist(), "sd": a_sd.tolist(), "knots": [k.tolist() for k in ks]}
            if encode
            else {"mu": a_mu, "sd": a_sd, "knots": ks}
        )
    if "tensor_caps" in state:
        lo, hi = state["tensor_caps"]
        a_lo, a_hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        out["tensor_caps"] = [a_lo.tolist(), a_hi.tolist()] if encode else (a_lo, a_hi)
    if "tensor_keep" in state:
        keep = np.asarray(state["tensor_keep"], dtype=bool)
        out["tensor_keep"] = keep.tolist() if encode else keep
    if "train_range" in state:
        tr = state["train_range"]
        out["train_range"] = {str(k): [float(v[0]), float(v[1])] for k, v in tr.items()}
    return out


def _calendar_basis_serde(state: dict[str, Any] | None, *, encode: bool) -> dict[str, Any] | None:
    if state is None:
        return None
    t0 = state.get("t0")
    return {
        "t0": None if t0 is None else (str(pd.Timestamp(t0)) if encode else pd.Timestamp(t0)),
        "span_sec": float(state["span_sec"]),
        "span_days": float(state["span_days"]),
        "n_harmonics": int(state["n_harmonics"]),
        "n_cols": int(state["n_cols"]),
    }


def _interp_sorted_q(sorted_vals: np.ndarray, q: float) -> tuple[float, float, float]:
    pos = q * (len(sorted_vals) - 1)
    lo = int(np.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return float(sorted_vals[lo]), float(sorted_vals[hi]), float(pos - lo)


def _empirical_quad_nodes(vals_1d: np.ndarray, quad_u: np.ndarray) -> np.ndarray:
    """Quadrature nodes for ``E_{\\hat P}[g(Z)]`` over finite empirical draws ``vals_1d``.

    When the pool has ``m <= len(quad_u)`` finite draws, returning all ``m`` draws
    evaluates the empirical expectation ``(1/m) sum_i g(z_i)`` with zero quadrature
    error (avoiding linear-quantile endpoint half-weighting on small or tied pools).
    For larger pools, midpoint nodes on the empirical step inverse CDF
    ``z_sorted[floor(u * m)]`` preserve the empirical measure as ``len(quad_u)`` grows.
    """
    fin = np.sort(vals_1d[np.isfinite(vals_1d)])
    m = len(fin)
    if m == 0:
        return np.full(len(quad_u), np.nan, dtype=float)
    if m <= len(quad_u):
        return fin
    idx = np.minimum((quad_u * m).astype(int), m - 1)
    return fin[idx]


# A seasonal response needs half a year to be told from the trend, and must cut the
# out-of-fold unexplained variance by at least this much to be switched on by "auto".
_SEASON_MIN_DAYS = 180.0
_SEASON_FVU_GAIN = 0.005
_SEASON_BINS = 73  # five-day phase bins for integrating a season-dependent response
# Reliability certificate: residual variance a met x season product may still explain.
_SEASON_RC_MAX = 0.02
# "auto" physical met x met interaction terms: same out-of-fold variance gate, and the
# rollout certificate's ceiling on residual variance a nonlinear met model still explains.
_INTER_FVU_GAIN = 0.005
_NONLINEAR_RC_MAX = 0.05
_TENSOR_MAX_VARS = 6  # 15 pairs of 7 x 7 spline products at most
_TENSOR_MIN_SUPPORT = 0.05  # a product non-zero on fewer rows is not estimable


def _tensor_products(
    X: np.ndarray,
    widths: Sequence[int],
    caps: tuple[np.ndarray, np.ndarray],
    keep: np.ndarray | None = None,
) -> np.ndarray:
    """Every product of one variable's basis column with another variable's.

    These are tensor-product spline terms, ``g_jk(W_j, W_k)``. A pair of hinge
    bases gives a piecewise-bilinear surface, which can represent a threshold
    that needs both variables at once.

    Products are restricted to the region the data support:

    * Each factor is clipped to its training 1-99% range (``caps``) before the
      multiplication. A hinge grows linearly beyond the data, so a product
      would grow quadratically.
    * ``keep`` drops products that are non-zero on fewer than
      ``_TENSOR_MIN_SUPPORT`` of the training rows. Once standardised, such a
      column is a handful of high-leverage points. On a 120-day record three
      such columns made one held-out fold miss by 26 sd, and its MSE fell from
      1.27 to 0.19 without them.

    The main effects keep their full basis.
    """
    Xc = np.clip(X, caps[0][None, :], caps[1][None, :])
    edges = np.cumsum([0, *widths])
    blocks = [Xc[:, edges[j] : edges[j + 1]] for j in range(len(widths))]
    prods = [
        (bj[:, :, None] * bk[:, None, :]).reshape(len(X), -1)
        for a, bj in enumerate(blocks)
        for bk in blocks[a + 1 :]
    ]
    if not prods:
        return X
    P = np.hstack(prods)
    return np.hstack([X, P if keep is None else P[:, keep]])


def _annual_phase(index: pd.DatetimeIndex) -> np.ndarray:
    """Annual phase ``tau`` in radians, from day of year and hour."""
    idx = pd.DatetimeIndex(index)
    return 2.0 * np.pi * ((idx.dayofyear.to_numpy() - 1) + idx.hour.to_numpy() / 24.0) / 365.25


def _season_design(B: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """``[B, B cos tau, B sin tau]``: a met response whose coefficients vary smoothly with season."""
    c, s_ = np.cos(tau)[:, None], np.sin(tau)[:, None]
    return np.hstack([B, B * c, B * s_])


def _phase_bins(tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bin index per row and bin-centre phases for ``_SEASON_BINS`` equal phase bins."""
    width = 2.0 * np.pi / _SEASON_BINS
    idx = np.floor(np.mod(tau, 2.0 * np.pi) / width).astype(int) % _SEASON_BINS
    return idx, (np.arange(_SEASON_BINS) + 0.5) * width


def _season_rc(
    r: np.ndarray, X: np.ndarray, tau: np.ndarray, folds: Sequence[tuple[np.ndarray, np.ndarray]]
) -> float:
    """Out-of-fold share of residual variance that met x season products explain beyond met alone."""
    ok = np.isfinite(r) & np.all(np.isfinite(X), axis=1)
    if X.shape[1] == 0 or int(ok.sum()) < 48:
        return 0.0
    designs = (X, _season_design(X, tau))
    sse = []
    for Xd in designs:
        pred = np.full(len(r), np.nan)
        for tr, te in folds:
            tr_ok, te_ok = tr[ok[tr]], te[ok[te]]
            if len(tr_ok) < 10 or len(te_ok) == 0:
                continue
            pred[te_ok] = _ridge_predict(
                Xd[te_ok], *_ridge_fit(Xd[tr_ok], r[tr_ok, None], alpha=2.0)
            )[:, 0]
        m = ok & np.isfinite(pred)
        sse.append(float(np.sum((r[m] - pred[m]) ** 2)))
    m_all = ok
    sst = float(np.sum((r[m_all] - np.mean(r[m_all])) ** 2))
    return float(max(0.0, (sse[0] - sse[1]) / sst)) if sst > 1e-12 else 0.0


def _record_step(index: pd.DatetimeIndex) -> pd.Timedelta | None:
    """The record's step (its commonest spacing), or None when it has none."""
    if len(index) < 2 or not index.is_unique:
        return None
    # The mode, not the median: with half the rows dropped the median spacing is two steps.
    step = pd.Timedelta(pd.Series(index).diff().mode().iloc[0])
    return step if step > pd.Timedelta(0) else None


def _lagged_pairs(index: pd.DatetimeIndex, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Row positions ``(origin, target)`` whose timestamps lie exactly ``h`` steps apart.

    On a gap-free record these are ``0..n-h-1`` and ``h..n-1``. An index without a
    usable step (repeated stamps) falls back to those positions.
    """
    n, step = len(index), _record_step(index)
    if step is None:
        return np.arange(0, max(n - h, 0)), np.arange(h, max(n, h))
    origin = index.get_indexer(index - h * step)
    target = np.flatnonzero(origin >= 0)
    return origin[target], target


class _UnsupportedIntegration(ConfigError, ValueError):
    """Preserve the native ValueError contract for unsupported exact requests."""


class SeparableWorldModel:
    """Separable latent atmospheric world model (invertible above background; see :meth:`shortfall`)."""

    counterfactual_engine = "world_model"

    def __init__(self, config: WorldModelConfig | None = None, **kwargs: Any) -> None:
        self.config = (
            WorldModelConfig(**kwargs)
            if config is None
            else (WorldModelConfig(**{**config.__dict__, **kwargs}) if kwargs else config)
        )
        for attr, allowed in (
            ("backend", ("separable", "torch")),
            ("met_head", ("gam", "linear", "poly", "tree")),
            ("coordinate_order", ("auto", "warp_then_mix", "mix_then_warp")),
            ("met_season", ("auto", "on", "off")),
            ("met_interactions", (True, False, "auto", "tensor")),
        ):
            if getattr(self.config, attr) not in allowed:
                raise ValueError(
                    f"{attr} must be one of {allowed}, got {getattr(self.config, attr)!r}."
                )
        e1, e2 = np.empty(0, dtype=float), np.empty((0, 0), dtype=float)
        self._species: list[str] = []
        self._met_cols: list[str] = []
        (
            self._coord_order,
            self._n_cal,
            self._torch_device,
            self._last_decode_clamp_fraction,
            self._is_fitted,
        ) = "warp_then_mix", 0, "cpu", 0.0, False
        self._season_on = False
        self._season_info: dict[str, Any] = {"met_season": "off"}
        self._inter_on = self.config.met_interactions is True
        self._tensor_on = self.config.met_interactions == "tensor"
        self._inter_info: dict[str, Any] = {
            "met_interactions": "physical"
            if self._inter_on
            else ("tensor" if self._tensor_on else "off")
        }
        self._bg_offset, self._gammas, self._z_mu, self._z_sd = (
            e1.copy(),
            e1.copy(),
            e1.copy(),
            e1.copy(),
        )
        self._intercept, self._x_mu, self._x_sd, self._phi = (
            e1.copy(),
            e1.copy(),
            e1.copy(),
            e1.copy(),
        )
        self._tree_met_mean, self._train_met_mean_latent = e1.copy(), e1.copy()
        # Declared once: later fits store coefficient vectors of any shape here.
        self._coef_cal: np.ndarray
        self._coef_met: np.ndarray
        self._W, self._W_inv, self._coef_cal, self._coef_met, self._train_resid_centered = (
            e2.copy(),
            e2.copy(),
            e2.copy(),
            e2.copy(),
            e2.copy(),
        )
        self._train_shortfall: np.ndarray = e2.copy()
        self._nonneg_targets = True
        self._met_design_state: dict[str, Any] = {}
        self._cal_stats: tuple[np.ndarray, np.ndarray] = (e1.copy(), e1.copy())
        self._cal_basis: dict[str, Any] | None = None
        self._tree_model: Any = None
        self._torch_net: Any = None
        self.fit_metadata_: dict[str, Any] = {}

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("SeparableWorldModel must be fitted via .fit() before use.")

    def _sep_loss(self, rc: float, het: float, fvu: float, reg: float = 0.0) -> float:
        return self.config.lambda_rc * rc + self.config.lambda_het * het + 0.10 * fvu + reg

    def _finite_subset(
        self, df_s: pd.DataFrame, species: Sequence[str], met_cols: Sequence[str]
    ) -> tuple[pd.DataFrame, np.ndarray]:
        Y_raw = df_s[list(species)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        valid: npt.NDArray[np.bool_] = np.all(np.isfinite(Y_raw), axis=1)
        if met_cols:
            valid &= np.all(
                np.isfinite(
                    df_s[list(met_cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
                ),
                axis=1,
            )
        return df_s.loc[valid], Y_raw[valid]

    def _calendar_basis(self, index: pd.DatetimeIndex) -> np.ndarray:
        state = (
            self._cal_basis if self._cal_basis is not None else self._legacy_calendar_basis(index)
        )
        return _build_calendar_basis(index, n_harmonics=self.config.n_harmonics, state=state)

    def _legacy_calendar_basis(self, index: pd.DatetimeIndex) -> dict[str, Any]:
        state = _calendar_basis_state(index, n_harmonics=self.config.n_harmonics)
        width, k = int(self._n_cal), max(1, int(self.config.n_harmonics))
        buckets = {
            _calendar_basis_width(0.0, k): 0,
            _calendar_basis_width(90.0, k): 1,
            _calendar_basis_width(180.0, k): 2,
        }
        if width <= 0 or width not in buckets:
            return state
        lvl, sd = buckets[width], float(state["span_days"])
        return {
            **state,
            "span_days": min(sd, 89.0)
            if lvl == 0
            else (min(max(sd, 90.0), 179.0) if lvl == 1 else max(sd, 180.0)),
            "n_cols": width,
        }

    def _apply_power_encode(self, Y: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [_shifted_power(Y[:, m], float(self._gammas[m])) for m in range(Y.shape[1])]
        )

    def _apply_power_decode(self, Z: np.ndarray) -> np.ndarray:
        Y, clamped = np.empty_like(Z, dtype=float), 0
        for m in range(Z.shape[1]):
            Y[:, m], n_cl = _inv_shifted_power_checked(Z[:, m], float(self._gammas[m]))
            clamped += n_cl
        self._last_decode_clamp_fraction = float(clamped) / float(max(Z.size, 1))
        return Y

    def _has_bg(self) -> bool:
        return self._bg_offset.size > 0 and bool(np.any(self._bg_offset != 0.0))

    def _subtract_bg(self, Y: np.ndarray) -> np.ndarray:
        return np.maximum(Y - self._bg_offset[None, :], 0.0) if self._has_bg() else Y

    def _add_bg(self, Y_exc: np.ndarray) -> np.ndarray:
        return Y_exc + self._bg_offset[None, :] if self._has_bg() else Y_exc

    def shortfall(self, Y: np.ndarray | pd.DataFrame) -> np.ndarray:
        """The part of ``Y`` the latent coordinates cannot hold: ``Y - decode(encode(Y))``.

        The coordinates represent the excess over background, ``max(Y - bg, 0)``,
        so an hour below background is encoded as if it sat exactly at
        background. The same holds for a negative reading, since the power warp
        is defined on ``[0, inf)``. :meth:`normalise` (paired) and
        :meth:`counterfactual_rollout` carry this deficit additively as part of
        the hour's own disturbance, which keeps ``decode(encode(y)) +
        shortfall(y) == y``. Without it, every hour below background would come
        back raised to background. The result is zero wherever ``Y`` is
        representable, and NaN where ``Y`` is missing.
        """
        self._require_fitted()
        Y_arr = np.asarray(Y, dtype=float)
        Y_arr = Y_arr[:, None] if Y_arr.ndim == 1 else Y_arr
        out = np.full_like(Y_arr, np.nan)
        fin = np.all(np.isfinite(Y_arr), axis=1)
        if np.any(fin):
            clamp = self._last_decode_clamp_fraction
            gap = Y_arr[fin] - self.decode(self.encode(Y_arr[fin]))
            self._last_decode_clamp_fraction = clamp
            out[fin] = np.where(np.abs(gap) > 1e-9 * (1.0 + np.abs(Y_arr[fin])), gap, 0.0)
        return out

    def _resolve_background_offset(
        self, Y: np.ndarray, X_cal: np.ndarray, X_met: np.ndarray, X_met_raw: np.ndarray
    ) -> np.ndarray:
        """Resolve per-species regional background offset ``C_bg`` (0 when disabled)."""
        n, m_dim = Y.shape
        spec, bg = self.config.background, np.zeros(m_dim, dtype=float)
        if spec is None:
            return bg
        q = float(self.config.bg_quantile)
        if not (0.0 <= q < 0.5):
            raise ValueError(f"`bg_quantile` must lie in [0, 0.5), got {q!r}.")
        has_auto = spec == "auto" or (
            isinstance(spec, Mapping) and any(v == "auto" for v in spec.values())
        )
        proj: _FoldProjector | None = (
            _build_fold_projector(
                X_cal,
                X_met,
                X_met_raw,
                _day_interleaved_folds(n, block_len=24, n_splits=3, embargo=6),
            )
            if (has_auto and X_met.shape[1] > 0)
            else None
        )
        g_cands = (
            (float(self.config.fixed_gamma),)
            if self.config.fixed_gamma is not None
            else (0.0, 0.25, 0.5, 1.0)
        )
        for j, sp in enumerate(self._species):
            sp_spec: Any = spec.get(sp, 0.0) if isinstance(spec, Mapping) else spec
            if sp_spec is None:
                bg[j] = 0.0
            elif isinstance(sp_spec, (int, float, np.floating)):
                val = float(sp_spec)
                if val < 0.0:
                    raise ValueError(f"`background` must be non-negative, got {val!r}.")
                bg[j] = val
            elif sp_spec == "quantile":
                bg[j] = max(0.0, float(np.percentile(Y[:, j], 100.0 * q)))
            elif sp_spec == "auto":
                yj = Y[:, j]
                hi_bg = max(0.0, float(np.percentile(yj, 100.0 * max(q, 0.15))))
                if proj is None or hi_bg <= 1e-9 or float(np.min(yj)) < -1e-9:
                    continue
                best_l, best_b = float("inf"), 0.0
                for b_try in np.linspace(0.0, hi_bg, 7, dtype=float):
                    y_exc = np.maximum(yj - float(b_try), 0.0)
                    for g_try in g_cands:
                        loss = self._sep_loss(
                            *_fast_oof_separability_proj(
                                _standardize_fit(_shifted_power(y_exc, g_try)[:, None])[0], proj
                            )
                        )
                        if loss < best_l:
                            best_l, best_b = loss, float(b_try)
                bg[j] = best_b
            else:
                raise ValueError(
                    f"`background` must be None, float, 'quantile', 'auto', or a species mapping; got {sp_spec!r}."
                )
        return bg

    def encode(self, Y: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Map physical observations ``(N, M)`` bijectively into latent coordinates."""
        self._require_fitted()
        Y_arr = np.asarray(Y, dtype=float)
        Y_exc = self._subtract_bg(Y_arr[:, None] if Y_arr.ndim == 1 else Y_arr)
        if self.config.backend != "torch" and self._coord_order == "mix_then_warp":
            return (self._apply_power_encode(Y_exc @ self._W.T) - self._z_mu[None, :]) / self._z_sd[
                None, :
            ]
        return (
            (self._apply_power_encode(Y_exc) - self._z_mu[None, :]) / self._z_sd[None, :]
        ) @ self._W.T

    def decode(self, S: np.ndarray) -> np.ndarray:
        """Map latent coordinates ``(N, M)`` inversely back to physical concentrations."""
        self._require_fitted()
        S_arr = np.asarray(S, dtype=float)
        S_arr = S_arr[:, None] if S_arr.ndim == 1 else S_arr
        if self.config.backend != "torch" and self._coord_order == "mix_then_warp":
            return self._add_bg(
                self._apply_power_decode(S_arr * self._z_sd[None, :] + self._z_mu[None, :])
                @ self._W_inv.T
            )
        return self._add_bg(
            self._apply_power_decode(
                (S_arr @ self._W_inv.T) * self._z_sd[None, :] + self._z_mu[None, :]
            )
        )

    @staticmethod
    def _augment_met_physics(
        df: pd.DataFrame, met_cols: Sequence[str]
    ) -> tuple[pd.DataFrame, list[str]]:
        cols, col_set, extra = list(met_cols), set(met_cols), {}

        def _num(c: str) -> np.ndarray:
            return pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)

        if "ws" in col_set and "wd" in col_set and not ({"u10", "v10"} <= col_set):
            ws, wd_rad = _num("ws"), np.deg2rad(_num("wd"))
            extra["_phys_u"], extra["_phys_v"] = -ws * np.sin(wd_rad), -ws * np.cos(wd_rad)
        if "ws" in col_set and "blh" in col_set:
            extra["_phys_vent"] = _num("ws") * _num("blh")
        temp_col = "temp" if "temp" in col_set else ("t2m" if "t2m" in col_set else None)
        if temp_col is not None and "ssrd" in col_set:
            extra["_phys_photo"] = _num(temp_col) * _num("ssrd")
        if not extra:
            return df, cols
        df_aug = df.copy()
        for k, v in extra.items():
            df_aug[k] = v
            cols.append(k)
        return df_aug, cols

    def _frame_phase(self, df: pd.DataFrame, tau: np.ndarray | None = None) -> np.ndarray:
        if tau is not None:
            return np.asarray(tau, dtype=float)
        if isinstance(df.index, pd.DatetimeIndex):
            return _annual_phase(df.index)
        if "date" in df.columns:
            return _annual_phase(pd.DatetimeIndex(pd.to_datetime(df["date"])))
        raise ValueError(
            "This world model's meteorological response varies with the season, so its features need each "
            "row's time: give the frame a DatetimeIndex or a 'date' column."
        )

    def _build_met_features(
        self,
        df: pd.DataFrame,
        *,
        fit_state: bool,
        tau: np.ndarray | None = None,
        base_only: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        X_des, X_raw = self._build_base_met_features(df, fit_state=fit_state)
        if self._season_on and not base_only and X_des.shape[1] > 0:
            X_des = _season_design(X_des, self._frame_phase(df, tau))
        return X_des, X_raw

    def _build_base_met_features(
        self, df: pd.DataFrame, *, fit_state: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        df_use, cols_use = (
            self._augment_met_physics(df, self._met_cols)
            if (self._inter_on and self._met_cols)
            else (df, list(self._met_cols))
        )
        X_raw = (
            df_use[cols_use].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            if cols_use
            else np.empty((len(df_use), 0), dtype=float)
        )
        if fit_state:
            X_des, self._met_design_state = _build_met_design(
                df_use,
                cols_use,
                met_head="gam" if self.config.met_head == "tree" else self.config.met_head,
                degree=self.config.met_degree,
                n_knots=self.config.n_knots,
            )
            train_range: dict[str, list[float]] = {}
            for col in self._met_cols:
                if col in df.columns:
                    vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
                    fin_v = vals[np.isfinite(vals)]
                    if fin_v.size > 0:
                        train_range[col] = [float(np.min(fin_v)), float(np.max(fin_v))]
            self._met_design_state["train_range"] = train_range
        else:
            X_des = _build_met_design(df_use, cols_use, state=self._met_design_state)[0]
        if self._tensor_on and X_des.shape[1] > 0:
            widths = self._met_block_widths(len(cols_use), X_des.shape[1])
            if fit_state:
                fin = np.where(np.isfinite(X_des), X_des, np.nan)
                caps = (
                    np.nan_to_num(np.nanpercentile(fin, 1, axis=0)),
                    np.nan_to_num(np.nanpercentile(fin, 99, axis=0)),
                )
                full = _tensor_products(X_des, widths, caps)[:, X_des.shape[1] :]
                support = np.mean(np.abs(np.nan_to_num(full)) > 1e-12, axis=0)
                self._met_design_state["tensor_caps"] = caps
                self._met_design_state["tensor_keep"] = support >= _TENSOR_MIN_SUPPORT
            X_des = _tensor_products(
                X_des,
                widths,
                self._met_design_state["tensor_caps"],
                self._met_design_state["tensor_keep"],
            )
        return X_des, X_raw

    def _met_block_widths(self, n_cols: int, width: int) -> list[int]:
        """Columns per variable in the base met design (gam: 1 + knots; linear: 1)."""
        st = self._met_design_state
        if str(st.get("met_head")) == "gam":
            return [1 + len(k) for k in st["gam_state"]["knots"]]
        return [width // max(n_cols, 1)] * n_cols

    def _met_effect_parts(
        self, B: np.ndarray, cols: np.ndarray | slice | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(a, b, c)`` with ``g(W, tau) = a + cos(tau) b + sin(tau) c`` for base design rows ``B``.

        ``cols`` restricts the sum to some base columns (one variable's block). A
        missing entry contributes nothing, as in :meth:`_predict_latent_components`.
        Without a seasonal response ``b`` and ``c`` are zero.
        """
        p = B.shape[1]
        sel = np.arange(p) if cols is None else np.arange(p)[cols]
        mu, sd, coef = self._x_mu[self._n_cal :], self._x_sd[self._n_cal :], self._coef_met
        nan = ~np.isfinite(B[:, sel])
        Bs = np.where(nan, mu[sel][None, :], B[:, sel])
        a = ((Bs - mu[sel][None, :]) / sd[sel][None, :]) @ coef[sel]
        if not self._season_on:
            zero = np.zeros_like(a)
            return a, zero, zero.copy()
        out = [a]
        for k in (1, 2):
            ik = sel + k * p
            obs = (~nan).astype(float)
            out[0] = out[0] - (obs * (mu[ik] / sd[ik])[None, :]) @ coef[ik]
            out.append((np.where(nan, 0.0, B[:, sel]) / sd[ik][None, :]) @ coef[ik])
        return out[0], out[1], out[2]

    @staticmethod
    def _at_phase(
        parts: tuple[np.ndarray, np.ndarray, np.ndarray], tau: float | np.ndarray
    ) -> np.ndarray:
        a, b, c = parts
        t = np.asarray(tau, dtype=float)
        if t.ndim == 1:
            t = t[:, None]
        return a + np.cos(t) * b + np.sin(t) * c

    def _met_observed(self, df: pd.DataFrame) -> npt.NDArray[np.bool_]:
        """Rows on which every met covariate is observed.

        The design matrices fill a missing entry with its training mean (the tree
        head with zero), so a missing row cannot be recognised from them.
        """
        if not self._met_cols:
            return np.ones(len(df), dtype=bool)
        W = df[self._met_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        return np.asarray(np.all(np.isfinite(W), axis=1), dtype=bool)

    def _complete_pool(self, pool_df: pd.DataFrame) -> pd.DataFrame:
        """The pool's rows with every met covariate observed; the others are no weather to draw."""
        ok = self._met_observed(pool_df)
        if ok.all():
            return pool_df
        if not ok.any():
            raise ValueError(f"no row of the weather pool has all of {self._met_cols} observed.")
        return pool_df.loc[ok]

    def _pool_parts(self, pool_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Seasonal met-effect parts for a weather pool (see :meth:`_complete_pool`)."""
        return self._met_effect_parts(
            self._build_met_features(pool_df, fit_state=False, base_only=True)[0]
        )

    def _predict_latent_components(
        self, X_cal: np.ndarray, X_met: np.ndarray, X_met_raw: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.config.backend == "torch":
            return self._predict_latent_torch(X_cal, X_met)
        if self.config.met_head == "tree" and self._tree_model is not None:
            base_cal = (
                _standardize_apply(X_cal, *self._cal_stats) @ self._coef_cal
                + self._intercept[None, :]
            )
            if X_met_raw is not None and X_met_raw.shape[1] > 0:
                preds = np.asarray(
                    self._tree_model.predict(np.nan_to_num(X_met_raw, nan=0.0)), dtype=float
                )
                return base_cal, (
                    preds[:, None] if preds.ndim == 1 else preds
                ) - self._tree_met_mean[None, :]
            return base_cal, np.zeros_like(base_cal)
        X_std = _standardize_apply(
            np.hstack([X_cal, X_met]) if X_met.shape[1] > 0 else X_cal, self._x_mu, self._x_sd
        )
        base_cal = X_std[:, : self._n_cal] @ self._coef_cal + self._intercept[None, :]
        return base_cal, (
            X_std[:, self._n_cal :] @ self._coef_met
            if X_met.shape[1] > 0
            else np.zeros_like(base_cal)
        )

    def fit(
        self, df: pd.DataFrame, target_cols: str | Sequence[str], met_cols: Sequence[str]
    ) -> SeparableWorldModel:
        """Fit bijective separable coordinate map and additive action dynamics."""
        df_s = _ensure_datetime_frame(df)
        tcols = [target_cols] if isinstance(target_cols, str) else list(target_cols)
        mcols = list(met_cols)
        if not tcols:
            raise ValueError("`target_cols` must be non-empty.")
        for c in [*tcols, *mcols]:
            if c not in df_s.columns:
                raise KeyError(f"Column {c!r} not found in DataFrame.")
        df_tr, Y = self._finite_subset(df_s, tcols, mcols)
        n, m_dim = Y.shape
        if n < 15:
            raise ValueError(f"Need at least 15 finite rows to fit SeparableWorldModel, got {n}.")
        self._species, self._met_cols = tcols, mcols
        self._season_on, self._season_info = False, {"met_season": "off"}

        idx_tr = pd.DatetimeIndex(df_tr.index)
        self._cal_basis = _calendar_basis_state(idx_tr, n_harmonics=self.config.n_harmonics)
        X_cal = _build_calendar_basis(idx_tr, state=self._cal_basis)
        self._choose_interactions(df_tr, Y, X_cal)
        X_met, X_met_raw = self._build_met_features(df_tr, fit_state=True)
        self._n_cal = X_cal.shape[1]
        self._bg_offset = self._resolve_background_offset(Y, X_cal, X_met, X_met_raw)
        Y_exc = self._subtract_bg(Y)

        if self.config.met_season == "on" and (
            self.config.backend == "torch" or self.config.met_head == "tree"
        ):
            raise ValueError(
                "met_season='on' needs the separable backend with a gam, linear or poly head; "
                f"got backend={self.config.backend!r}, met_head={self.config.met_head!r}."
            )
        if self.config.backend == "torch":
            self._coord_order = "warp_then_mix"
            if X_met_raw.shape[1] > 0:
                X_met, m_mu, m_sd = _standardize_fit(X_met_raw)
                stats = (m_mu, m_sd)
            else:
                X_met, stats = np.empty((len(Y_exc), 0), dtype=float), (np.empty(0), np.empty(0))
            self._met_design_state = {"met_head": "linear", "stats": stats}
            self._fit_torch(Y_exc, X_cal, X_met)
        else:
            tau_tr = _annual_phase(idx_tr)
            self._fit_separable_numpy(Y_exc, X_cal, X_met, X_met_raw, tau=tau_tr)
            if self._season_on:
                X_met = _season_design(X_met, tau_tr)

        self._is_fitted = True
        self._nonneg_targets = bool(np.min(Y) >= -1e-9)
        base_tr, met_tr = self._predict_latent_components(X_cal, X_met, X_met_raw)
        R_tr = self.encode(Y) - (base_tr + met_tr)
        self._train_resid_centered = R_tr - np.mean(R_tr, axis=0, keepdims=True)
        self._train_shortfall = np.nan_to_num(self.shortfall(Y), nan=0.0)
        phis = np.zeros(m_dim, dtype=float)
        # Dropped rows leave neighbours in the array that are not one step apart.
        prev, cur = _lagged_pairs(idx_tr, 1)
        if self.config.ar_persistence and len(cur) >= 15:
            for j in range(m_dim):
                a, b = R_tr[prev, j], R_tr[cur, j]
                if float(np.std(a)) > 1e-12 and float(np.std(b)) > 1e-12:
                    phis[j] = float(np.clip(np.corrcoef(a, b)[0, 1], 0.0, 0.98))
        self._phi = phis
        base_met_r2 = 0.0
        if X_met_raw.shape[1] > 0 and n >= 10:
            xm = np.nan_to_num(X_met_raw, nan=0.0)
            sst_b = float(np.sum((base_tr - np.mean(base_tr, axis=0, keepdims=True)) ** 2))
            if sst_b > 1e-12:
                base_met_r2 = float(
                    max(
                        0.0,
                        1.0
                        - float(
                            np.sum(
                                (base_tr - _ridge_predict(xm, *_ridge_fit(xm, base_tr, alpha=1.0)))
                                ** 2
                            )
                        )
                        / sst_b,
                    )
                )

        self.fit_metadata_ = {
            "n_train": int(n),
            "backend": self.config.backend,
            "met_head": self.config.met_head,
            "coordinate_order": self._coord_order,
            "gammas": [float(g) for g in self._gammas],
            "bg_offset": [float(b) for b in self._bg_offset],
            "latent_phi1": [float(p) for p in phis],
            "base_met_collinearity_r2": base_met_r2,
            **self._season_info,
            **self._inter_info,
        }
        return self

    def _optimize_single_gammas(
        self, Y: np.ndarray, proj: _FoldProjector, *, has_met: bool
    ) -> np.ndarray:
        from scipy.optimize import minimize_scalar

        m_dim = Y.shape[1]
        if self.config.fixed_gamma is not None:
            fg = float(self.config.fixed_gamma)
            return np.array(
                [fg if float(np.min(Y[:, j])) >= -1e-9 else 1.0 for j in range(m_dim)], dtype=float
            )
        gammas = np.ones(m_dim, dtype=float)
        if not has_met:
            return gammas
        gamma_grid = (1.0, 0.75, 0.5, 0.25, 0.0)
        for j in range(m_dim):
            yj = Y[:, j]
            if float(np.min(yj)) < -1e-9:
                continue

            def _loss_g(g: float, col: np.ndarray = yj) -> float:
                return self._sep_loss(
                    *_fast_oof_separability_proj(
                        _standardize_fit(_shifted_power(col, g)[:, None])[0], proj
                    )
                )

            scores = [_loss_g(g) for g in gamma_grid]
            best_idx = int(np.argmin(scores))
            best_g = gamma_grid[best_idx]
            lo_b, hi_b = max(0.0, best_g - 0.25), min(1.0, best_g + 0.25)
            if hi_b > lo_b + 1e-6:
                opt = minimize_scalar(
                    _loss_g, bounds=(lo_b, hi_b), method="bounded", options={"maxiter": 10}
                )
                if opt.success and float(opt.fun) < scores[best_idx] - 1e-4:
                    best_g = float(opt.x)
            gammas[j] = float(best_g)
        return gammas

    def _fit_separable_numpy(
        self,
        Y: np.ndarray,
        X_cal: np.ndarray,
        X_met: np.ndarray,
        X_met_raw: np.ndarray,
        *,
        tau: np.ndarray | None = None,
    ) -> None:
        from scipy.optimize import minimize

        n, m_dim = Y.shape
        proj = _build_fold_projector(
            X_cal, X_met, X_met_raw, _day_interleaved_folds(n, block_len=24, n_splits=3, embargo=6)
        )
        has_met, order_cfg, best_loss = (
            bool(X_met.shape[1] > 0),
            self.config.coordinate_order,
            float("inf"),
        )
        best_state: tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

        if order_cfg in ("auto", "warp_then_mix") or m_dim == 1 or not self.config.learn_mixing:
            gammas_w = self._optimize_single_gammas(Y, proj, has_met=has_met)
            Zn_w, z_mu_w, z_sd_w = _standardize_fit(
                np.column_stack([_shifted_power(Y[:, j], float(gammas_w[j])) for j in range(m_dim)])
            )
            if m_dim >= 2 and self.config.learn_mixing and has_met:

                def _loss_wtm(theta: np.ndarray) -> float:
                    t_c = np.clip(theta, -3.0, 3.0)
                    return self._sep_loss(
                        *_fast_oof_separability_proj(Zn_w @ _lu_matrix(t_c, m_dim).T, proj),
                        reg=self.config.lambda_reg * float(np.sum(t_c**2)),
                    )

                theta0 = np.zeros(m_dim * (m_dim - 1), dtype=float)
                l0 = _loss_wtm(theta0)
                res = minimize(
                    _loss_wtm, theta0, method="Powell", options={"maxfev": 25 * m_dim, "ftol": 1e-4}
                )
                W_w, loss_wtm = (
                    _lu_matrix(np.clip(res.x, -3.0, 3.0) if float(res.fun) < l0 else theta0, m_dim),
                    float(min(l0, res.fun)),
                )
            else:
                W_w, loss_wtm = (
                    np.eye(m_dim, dtype=float),
                    self._sep_loss(*_fast_oof_separability_proj(Zn_w, proj)),
                )
            best_loss, best_state = loss_wtm, ("warp_then_mix", gammas_w, z_mu_w, z_sd_w, W_w)

        if (
            order_cfg in ("auto", "mix_then_warp")
            and m_dim >= 2
            and self.config.learn_mixing
            and has_met
            and float(np.min(Y)) >= -1e-9
        ):
            n_params = m_dim * (m_dim - 1)
            g_cands_mtw = (
                (float(self.config.fixed_gamma),)
                if self.config.fixed_gamma is not None
                else (1.0, 0.5, 0.0)
            )

            def _eval_mtw(theta: np.ndarray) -> tuple[float, np.ndarray]:
                t_pos = np.clip(theta, 0.0, 2.5)
                W = _lu_matrix(t_pos, m_dim)
                C = np.maximum(Y, 0.0) @ W.T
                Z_m = np.empty_like(C)
                for j in range(m_dim):
                    best_lj, best_col = float("inf"), C[:, j]
                    for gc in g_cands_mtw:
                        col_p = _shifted_power(C[:, j], gc)[:, None]
                        lj = self._sep_loss(
                            *_fast_oof_separability_proj(_standardize_fit(col_p)[0], proj)
                        )
                        if lj < best_lj:
                            best_lj, best_col = lj, col_p[:, 0]
                    Z_m[:, j] = best_col
                return float(
                    self._sep_loss(
                        *_fast_oof_separability_proj(_standardize_fit(Z_m)[0], proj),
                        reg=self.config.lambda_reg * float(np.sum(t_pos**2)),
                    )
                ), W

            loss_z, W_z = _eval_mtw(np.zeros(n_params, dtype=float))
            res_m = minimize(
                lambda th: _eval_mtw(th)[0],
                np.full(n_params, 0.25),
                method="Powell",
                options={"maxfev": 20 * m_dim, "ftol": 1e-4},
            )
            loss_opt, W_opt = _eval_mtw(res_m.x)
            loss_mtw, W_m = (loss_opt, W_opt) if loss_opt < loss_z else (loss_z, W_z)
            if order_cfg == "mix_then_warp" or loss_mtw < best_loss - 1e-4:
                C_best = np.maximum(Y, 0.0) @ W_m.T
                g_ref = self._optimize_single_gammas(C_best, proj, has_met=has_met)
                _, z_mu_m, z_sd_m = _standardize_fit(
                    np.column_stack(
                        [_shifted_power(C_best[:, j], float(g_ref[j])) for j in range(m_dim)]
                    )
                )
                best_state, best_loss = ("mix_then_warp", g_ref, z_mu_m, z_sd_m, W_m), loss_mtw
        elif best_state is None:
            # Explicit mix_then_warp fallback when has_met is False or Y has negative values:
            # with identity mixing W = I, mix_then_warp and warp_then_mix coincide.
            gammas_fb = self._optimize_single_gammas(Y, proj, has_met=has_met)
            _, z_mu_fb, z_sd_fb = _standardize_fit(
                np.column_stack(
                    [_shifted_power(Y[:, j], float(gammas_fb[j])) for j in range(m_dim)]
                )
            )
            best_state = (
                "mix_then_warp" if order_cfg == "mix_then_warp" else "warp_then_mix",
                gammas_fb,
                z_mu_fb,
                z_sd_fb,
                np.eye(m_dim, dtype=float),
            )

        assert best_state is not None
        self._coord_order, self._gammas, self._z_mu, self._z_sd, W_f = best_state
        cond_w = float(np.linalg.cond(W_f)) if W_f.size > 0 else 1.0
        if not np.isfinite(cond_w) or cond_w > 1e6:
            warnings.warn(
                f"World-model mixing matrix W is ill-conditioned (cond={cond_w:.3g}); falling back to identity.",
                RuntimeWarning,
                stacklevel=2,
            )
            W_f, cond_w = np.eye(W_f.shape[0], dtype=float), 1.0
        self._W, self._w_cond, self._W_inv = W_f, cond_w, np.linalg.inv(W_f)

        S = (
            (self._apply_power_encode(Y @ self._W.T) - self._z_mu[None, :]) / self._z_sd[None, :]
            if self._coord_order == "mix_then_warp"
            else ((self._apply_power_encode(Y) - self._z_mu[None, :]) / self._z_sd[None, :])
            @ self._W.T
        )
        if self.config.met_head == "tree":
            self._fit_tree_action_head(S, X_cal, X_met_raw)
        else:
            X_met = self._choose_season_response(S, X_cal, X_met, X_met_raw, tau)
            coef, y_mu, x_mu, x_sd, _ = _ridge_cv_fit(
                np.hstack([X_cal, X_met]) if X_met.shape[1] > 0 else X_cal,
                S,
                alphas=self.config.alphas,
            )
            self._coef_cal, self._coef_met, self._intercept, self._x_mu, self._x_sd = (
                coef[: self._n_cal],
                coef[self._n_cal :],
                y_mu,
                x_mu,
                x_sd,
            )

    def _choose_interactions(self, df_tr: pd.DataFrame, Y: np.ndarray, X_cal: np.ndarray) -> None:
        """Decide ``met_interactions="auto"``: off, the physical products, or tensor-product splines.

        The met head is additive across variables. A stagnation build-up that
        needs both a low wind and a shallow boundary layer is not a sum of
        single-variable effects, and the linear RC cannot see what it leaves.

        Two candidates for the missing terms:

        * The physical products (ventilation ``ws * blh``, the wind vector,
          ``temp * ssrd``). They exist only for those column names.
        * Tensor-product splines: every product of one variable's basis
          column with another's. They are piecewise bilinear, so they can
          represent a two-variable threshold whatever the columns are called.

        On synthetic records the hourly error fell as follows:

        * stagnation: 3.71 additive, 1.98 physical, 0.62 tensor;
        * a cold-and-humid build-up the physical products do not cover: 2.75
          additive, 0.78 tensor.

        Without an interaction the tensor terms overfit (0.41 to 0.52), so
        each candidate must beat "off" on the out-of-fold unexplained variance
        of the ``log1p``-standardised target, in the coordinate search's
        blocked folds, by more than ``_INTER_FVU_GAIN``. The best one wins.
        """
        mode = self.config.met_interactions
        self._inter_on, self._tensor_on = mode is True, mode == "tensor"
        self._inter_info = {
            "met_interactions": "physical"
            if self._inter_on
            else ("tensor" if self._tensor_on else "off")
        }
        if mode != "auto" or not self._met_cols:
            return
        if self.config.backend == "torch" or self.config.met_head == "tree":
            return
        candidates: dict[str, tuple[bool, bool]] = {"off": (False, False)}
        if len(self._augment_met_physics(df_tr, self._met_cols)[1]) > len(self._met_cols):
            candidates["physical"] = (True, False)
        if (
            self.config.met_head in ("gam", "linear")
            and 2 <= len(self._met_cols) <= _TENSOR_MAX_VARS
        ):
            candidates["tensor"] = (False, True)
        if len(candidates) == 1:
            self._inter_info = {
                "met_interactions": "off",
                "interaction_reason": "no candidate interaction terms for these columns",
            }
            return
        S0 = _standardize_fit(np.log1p(np.maximum(Y, 0.0)))[0]
        folds = _day_interleaved_folds(len(S0), block_len=24, n_splits=3, embargo=6)
        fvu = {}
        # Each candidate is scored at its own best ridge penalty, as the final fit
        # will be. At a fixed alpha the 49 spline products of a 120-day record
        # scored 0.49 against 0.20 for "off", though the fitted model was the most
        # accurate of the three.
        for name, (phys, tens) in candidates.items():
            self._inter_on, self._tensor_on = phys, tens
            X_m, X_r = self._build_met_features(df_tr, fit_state=True)
            fvu[name] = min(
                _fast_oof_separability_proj(
                    S0, _build_fold_projector(X_cal, X_m, X_r, folds, alpha_mean=float(a))
                )[2]
                for a in self.config.alphas
            )
        best = min(fvu, key=lambda k: fvu[k])
        choice = best if fvu["off"] - fvu[best] > _INTER_FVU_GAIN else "off"
        self._inter_on, self._tensor_on = candidates[choice]
        self._inter_info = {
            "met_interactions": choice,
            **{f"interaction_fvu_{k}": float(v) for k, v in fvu.items()},
        }

    def _choose_season_response(
        self,
        S: np.ndarray,
        X_cal: np.ndarray,
        X_met: np.ndarray,
        X_met_raw: np.ndarray,
        tau: np.ndarray | None,
    ) -> np.ndarray:
        """Return the met design, with season-varying coefficients when ``met_season`` calls for them.

        A met response that differs between winter and summer cannot be written as
        ``g(W)``. The additive model then splits the difference between the calendar
        term and the residual, and leaves part of the weather in the normalised
        series. ``"auto"`` adds ``B cos(tau)`` and ``B sin(tau)`` to the met design
        ``B`` when the record spans at least half a year and the out-of-fold
        unexplained variance falls by more than ``_SEASON_FVU_GAIN``.
        """
        mode = self.config.met_season
        span = float((self._cal_basis or {}).get("span_days", 0.0))
        if mode == "off" or X_met.shape[1] == 0 or tau is None:
            return X_met
        if span < _SEASON_MIN_DAYS:
            if mode == "on":
                raise ValueError(
                    f"met_season='on' needs a record of at least {_SEASON_MIN_DAYS:.0f} days to tell a "
                    f"seasonal response from the trend; this one spans {span:.0f}."
                )
            self._season_info = {
                "met_season": "off",
                "season_reason": "record shorter than 180 days",
            }
            return X_met
        X_aug = _season_design(X_met, tau)
        info: dict[str, Any] = {}
        if mode == "auto":
            folds = _day_interleaved_folds(len(S), block_len=24, n_splits=3, embargo=6)
            fvu_off = _fast_oof_separability_proj(
                S, _build_fold_projector(X_cal, X_met, X_met_raw, folds)
            )[2]
            fvu_on = _fast_oof_separability_proj(
                S, _build_fold_projector(X_cal, X_aug, X_met_raw, folds)
            )[2]
            info = {"season_fvu_off": float(fvu_off), "season_fvu_on": float(fvu_on)}
            if not (fvu_off - fvu_on > _SEASON_FVU_GAIN):
                self._season_info = {"met_season": "off", **info}
                return X_met
        self._season_on = True
        self._season_info = {"met_season": "on", **info}
        return X_aug

    def _fit_tree_action_head(
        self, S: np.ndarray, X_cal: np.ndarray, X_met_raw: np.ndarray
    ) -> None:
        from sklearn.ensemble import ExtraTreesRegressor

        _, cal_mu, cal_sd = _standardize_fit(X_cal)
        self._cal_stats = (cal_mu, cal_sd)
        c_coef, c_int, _, _ = _ridge_fit(X_cal, S, alpha=1.0)
        if X_met_raw.shape[1] == 0:
            self._coef_cal, self._intercept, self._tree_model, self._tree_met_mean = (
                c_coef,
                c_int,
                None,
                np.zeros(S.shape[1], dtype=float),
            )
            return
        X_clean = np.nan_to_num(X_met_raw, nan=0.0)
        et = ExtraTreesRegressor(
            n_estimators=60, min_samples_leaf=5, random_state=self.config.seed, n_jobs=1
        )

        def _fit_et(resid: np.ndarray) -> np.ndarray:
            et.fit(X_clean, resid if S.shape[1] > 1 else resid[:, 0])
            g = np.asarray(et.predict(X_clean), dtype=float)
            return g[:, None] if g.ndim == 1 else g

        g0 = _fit_et(S - _ridge_predict(X_cal, c_coef, c_int, cal_mu, cal_sd))
        c_coef, c_int, _, _ = _ridge_fit(
            X_cal, S - (g0 - np.mean(g0, axis=0, keepdims=True)), alpha=1.0
        )
        g1 = _fit_et(S - _ridge_predict(X_cal, c_coef, c_int, cal_mu, cal_sd))
        self._coef_cal, self._intercept, self._tree_model, self._tree_met_mean = (
            c_coef,
            c_int,
            et,
            np.mean(g1, axis=0),
        )

    def _fit_torch(self, Y: np.ndarray, X_cal: np.ndarray, X_met: np.ndarray) -> None:
        from ..utils._omp import import_torch

        torch = import_torch()
        import torch.nn as nn

        torch.manual_seed(self.config.seed)
        dev_req = str(self.config.device).lower()
        dev = (
            (
                "cuda"
                if torch.cuda.is_available()
                else (
                    "mps"
                    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                    else "cpu"
                )
            )
            if dev_req == "auto"
            else dev_req
        )
        self._torch_device = dev

        n, m_dim = Y.shape
        can_power = np.array([float(np.min(Y[:, j])) >= -1e-9 for j in range(m_dim)], dtype=bool)
        init_g = (
            np.clip(float(self.config.fixed_gamma), 1e-3, 1.0 - 1e-3)
            if self.config.fixed_gamma is not None
            else 0.5
        )
        _, self._z_mu, self._z_sd = _standardize_fit(
            np.column_stack(
                [_shifted_power(Y[:, j], init_g if can_power[j] else 1.0) for j in range(m_dim)]
            )
        )
        Zc_np, cal_mu, cal_sd = _standardize_fit(X_cal)
        self._cal_stats = (cal_mu, cal_sd)

        def _t(a: np.ndarray, dt: Any = torch.float32) -> Any:
            return torch.tensor(a, dtype=dt, device=dev)

        t_Y, t_C, t_can_pow, t_z_mu, t_z_sd = (
            _t(Y),
            _t(Zc_np),
            _t(can_power, torch.bool),
            _t(self._z_mu),
            _t(self._z_sd),
        )
        t_W = (
            _t(X_met)
            if X_met.shape[1] > 0
            else torch.empty((n, 0), dtype=torch.float32, device=dev)
        )
        hidden, n_cal, n_met = int(self.config.torch_hidden), Zc_np.shape[1], X_met.shape[1]
        learn_mix, train_gamma = (
            bool(m_dim >= 2 and self.config.learn_mixing and n_met > 0),
            self.config.fixed_gamma is None,
        )

        class _SeparableNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.theta_g = nn.Parameter(
                    torch.full(
                        (m_dim,), float(np.log(init_g / (1.0 - init_g))), dtype=torch.float32
                    ),
                    requires_grad=train_gamma,
                )
                n_tri = (m_dim * (m_dim - 1)) // 2
                self.theta_l = nn.Parameter(
                    torch.zeros(n_tri, dtype=torch.float32), requires_grad=learn_mix
                )
                self.theta_u = nn.Parameter(
                    torch.zeros(n_tri, dtype=torch.float32), requires_grad=learn_mix
                )
                self.cal_head = nn.Linear(n_cal, m_dim)
                self.met_net: nn.Module | None = (
                    nn.Sequential(nn.Linear(n_met, hidden), nn.SiLU(), nn.Linear(hidden, m_dim))
                    if n_met > 0
                    else None
                )

            def gammas_tensor(self) -> Any:
                g = torch.sigmoid(self.theta_g)
                return torch.where(t_can_pow, g, torch.ones_like(g))

            def mix_matrix(self) -> Any:
                eye = torch.eye(m_dim, dtype=torch.float32, device=t_Y.device)
                if not learn_mix:
                    return eye
                L, U, kl, ku = eye.clone(), eye.clone(), 0, 0
                for i in range(m_dim):
                    for j in range(i):
                        L[i, j], kl = torch.clamp(self.theta_l[kl], -3.0, 3.0), kl + 1
                    for j in range(i + 1, m_dim):
                        U[i, j], ku = torch.clamp(self.theta_u[ku], -3.0, 3.0), ku + 1
                return L @ U

            def encode_t(self, y_t: Any) -> Any:
                g, x = self.gammas_tensor()[None, :], torch.clamp(y_t, min=0.0) + 1.0
                log_x, small = torch.log(x), torch.abs(g) < 1e-4
                pow_y = torch.where(
                    small,
                    log_x * (1.0 + 0.5 * g * log_x),
                    (torch.pow(x, g) - 1.0) / torch.where(small, torch.ones_like(g), g),
                )
                return (
                    (torch.where(t_can_pow[None, :], pow_y, y_t) - t_z_mu[None, :])
                    / t_z_sd[None, :]
                ) @ self.mix_matrix().t()

            def forward_actions(self, c_t: Any, w_t: Any) -> tuple[Any, Any]:
                base = self.cal_head(c_t)
                if self.met_net is None or w_t.shape[1] == 0:
                    return base, torch.zeros_like(base)
                m_eff = self.met_net(w_t)
                return base, m_eff - m_eff.mean(dim=0, keepdim=True)

        net = _SeparableNet().to(dev)
        n_epochs = max(10, int(self.config.torch_epochs))
        opt = torch.optim.AdamW(net.parameters(), lr=float(self.config.torch_lr), weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=n_epochs, eta_min=max(float(self.config.torch_lr) * 0.05, 1e-4)
        )

        def _corr2(A: Any, B: Any) -> Any:
            if B.shape[1] == 0:
                return torch.tensor(0.0, device=dev)
            Ac, Bc = A - A.mean(dim=0, keepdim=True), B - B.mean(dim=0, keepdim=True)
            return torch.mean(
                (
                    (Ac / torch.sqrt(torch.sum(Ac * Ac, dim=0, keepdim=True) + 1e-8)).t()
                    @ (Bc / torch.sqrt(torch.sum(Bc * Bc, dim=0, keepdim=True) + 1e-8))
                )
                ** 2
            )

        net.train()
        for _ in range(n_epochs):
            opt.zero_grad()
            S = net.encode_t(t_Y)
            base, m_eff = net.forward_actions(t_C, t_W)
            R = S - (base + m_eff)
            loss = (
                torch.mean(R * R) / torch.clamp(torch.mean(S * S), min=1e-4)
                + self.config.lambda_rc * _corr2(R, t_W)
                + self.config.lambda_het * (_corr2(R * R, t_W) + _corr2(R * R, m_eff.detach()))
                + self.config.lambda_reg * (torch.sum(net.theta_l**2) + torch.sum(net.theta_u**2))
            )
            loss.backward()
            opt.step()
            sched.step()

        net.eval()
        with torch.no_grad():
            self._gammas = net.gammas_tensor().detach().cpu().numpy().astype(float)
            self._W = net.mix_matrix().detach().cpu().numpy().astype(float)
            self._W_inv = np.linalg.inv(self._W)
            self._train_met_mean_latent = (
                net.met_net(t_W).detach().cpu().numpy().astype(float).mean(axis=0)
                if (net.met_net is not None and t_W.shape[1] > 0)
                else np.zeros(m_dim, dtype=float)
            )
        self._torch_net = net

    def _predict_latent_torch(
        self, X_cal: np.ndarray, X_met: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        from ..utils._omp import import_torch

        torch = import_torch()
        t_C = torch.tensor(
            _standardize_apply(X_cal, *self._cal_stats),
            dtype=torch.float32,
            device=self._torch_device,
        )
        net = self._torch_net
        with torch.no_grad():
            base = net.cal_head(t_C).detach().cpu().numpy().astype(float)
            m_eff = (
                net.met_net(torch.tensor(X_met, dtype=torch.float32, device=self._torch_device))
                .detach()
                .cpu()
                .numpy()
                .astype(float)
                - self._train_met_mean_latent[None, :]
                if (net.met_net is not None and X_met.shape[1] > 0)
                else np.zeros_like(base)
            )
        return base, m_eff

    def _factual(self, df: pd.DataFrame) -> np.ndarray:
        self._require_fitted()
        df_s = _ensure_datetime_frame(df)
        base, met = self._predict_latent_components(
            self._calendar_basis(pd.DatetimeIndex(df_s.index)),
            *self._build_met_features(df_s, fit_state=False),
        )
        out = np.array(self.decode(base + met), dtype=float)
        out[~self._met_observed(df_s)] = np.nan
        return out

    def _calendar_terms(self, df_s: pd.DataFrame) -> dict[str, np.ndarray]:
        index = pd.DatetimeIndex(df_s.index)
        mu, sd = (
            self._cal_stats
            if (self.config.met_head == "tree" and self._tree_model is not None)
            else (self._x_mu[: self._n_cal], self._x_sd[: self._n_cal])
        )
        Z = _standardize_apply(self._calendar_basis(index), mu, sd)
        return {
            name: Z[:, cols] @ self._coef_cal[cols]
            for name, cols in _calendar_basis_groups(
                self._cal_basis or self._legacy_calendar_basis(index)
            ).items()
        }

    def _met_term_parts(
        self, df_s: pd.DataFrame
    ) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None:
        """Per-variable ``(a, b, c)`` parts of the met effect, or None when it is not a per-variable sum."""
        cols = self._met_cols
        if not cols:
            return {}
        state = self._met_design_state
        head = str(state["met_head"])
        if (
            self.config.met_head == "tree"
            or (head == "poly" and len(cols) > 1)
            or (self._inter_on and len(self._augment_met_physics(df_s, cols)[1]) > len(cols))
            or self._tensor_on
        ):
            return None
        B = self._build_met_features(df_s, fit_state=False, base_only=True)[0]
        widths = (
            [1 + len(k) for k in state["gam_state"]["knots"]]
            if head == "gam"
            else [B.shape[1] // len(cols)] * len(cols)
        )
        edges = np.cumsum([0, *widths])
        return {
            col: self._met_effect_parts(B, slice(int(edges[j]), int(edges[j + 1])))
            for j, col in enumerate(cols)
        }

    def _met_terms(self, df_s: pd.DataFrame) -> dict[str, np.ndarray] | None:
        parts = self._met_term_parts(df_s)
        if parts is None:
            return None
        if not parts:
            return {}
        tau = self._frame_phase(df_s) if self._season_on else np.zeros(len(df_s))
        return {col: self._at_phase(pc, tau) for col, pc in parts.items()}

    def _quadrature_mean(
        self,
        anchor: np.ndarray,
        effect: np.ndarray | Callable[[float], np.ndarray],
        n_quad: int = 64,
        *,
        phase: np.ndarray | None = None,
    ) -> np.ndarray:
        """Exact mean of the decoded state over a pool of weather effects.

        ``effect`` is the pool, one row per draw. Under a seasonal response it is a
        callable giving the pool at a phase, and ``phase`` holds each anchor row's
        own phase: the rows are integrated in five-day phase bins.
        """
        if callable(effect):
            if phase is None:
                raise ValueError("a phase-dependent effect needs each anchor row's phase")
            out = np.full(len(anchor), np.nan)
            bin_idx, centres = _phase_bins(np.asarray(phase, dtype=float))
            for b_i in np.unique(bin_idx):
                sel = bin_idx == b_i
                out[sel] = self._quadrature_mean(anchor[sel], effect(float(centres[b_i])), n_quad)
            return out
        quad_u = (np.arange(n_quad, dtype=float) + 0.5) / float(n_quad)
        out, valid = np.full(len(anchor), np.nan), np.isfinite(anchor[:, 0])
        if not np.any(valid):
            return out
        bg0 = float(self._bg_offset[0]) if self._bg_offset.size > 0 else 0.0
        if self._coord_order == "mix_then_warp":
            z_a = anchor * self._z_sd[None, :] + self._z_mu[None, :]
            delta = _empirical_quad_nodes((effect * self._z_sd[None, :])[:, 0], quad_u)
            nq_eff = len(delta)
            out[valid] = (
                np.mean(
                    self._apply_power_decode(
                        (z_a[valid, 0:1] + delta[None, :]).reshape(-1, 1)
                    ).reshape(-1, nq_eff)
                    * float(self._W_inv[0, 0]),
                    axis=1,
                )
                + bg0
            )
        else:
            zn_a, delta = (
                anchor @ self._W_inv.T,
                _empirical_quad_nodes((effect @ self._W_inv.T)[:, 0], quad_u),
            )
            nq_eff = len(delta)
            z = (zn_a[valid, 0:1] + delta[None, :]).reshape(-1, 1) * self._z_sd[
                None, :
            ] + self._z_mu[None, :]
            out[valid] = np.mean(self._apply_power_decode(z).reshape(-1, nq_eff), axis=1) + bg0
        return out

    def _audit_met_names(self, df: pd.DataFrame) -> list[str]:
        """Include derived physical coordinates in the same order as the raw matrix."""
        if self._inter_on:
            return self._augment_met_physics(df.iloc[:0], self._met_cols)[1]
        return self._met_cols

    def audit(self, df: pd.DataFrame, *, nonlinear: bool = False) -> dict[str, Any]:
        """Run factual separability audit in raw vs learned latent coordinates."""
        self._require_fitted()
        df_v, Y = self._finite_subset(_ensure_datetime_frame(df), self._species, self._met_cols)
        X_met, X_met_raw = self._build_met_features(df_v, fit_state=False)
        met_names = self._audit_met_names(df_v)
        S = self.encode(Y)
        base_lat, met_lat = self._predict_latent_components(
            self._calendar_basis(pd.DatetimeIndex(df_v.index)), X_met, X_met_raw
        )
        S_fact, Y_fact = base_lat + met_lat, self.decode(base_lat + met_lat)
        folds = _day_interleaved_folds(len(df_v), block_len=24, n_splits=3, embargo=6)
        raw_sp, lat_dim = {}, {}
        for j, sp in enumerate(self._species):
            raw_sp[sp] = counterfactual_separability_audit(
                Y[:, j],
                Y_fact[:, j],
                X_met_raw,
                folds=folds,
                nonlinear=nonlinear,
                met_names=met_names,
                n_boot=0,
                seed=self.config.seed,
            )
            lat_dim[f"latent_{j}"] = counterfactual_separability_audit(
                S[:, j],
                S_fact[:, j],
                X_met_raw,
                folds=folds,
                nonlinear=nonlinear,
                met_names=met_names,
                n_boot=0,
                seed=self.config.seed,
            )

        def _mk(d: Mapping[str, dict[str, Any]], k: str) -> float:
            values = np.asarray([v[k] for v in d.values()], dtype=float)
            return float(np.nanmean(values)) if not np.isnan(values).all() else float("nan")

        # A met response that changes with the season leaves residual structure that
        # is a product of met and season. The linear RC cannot see it, since the
        # product is uncorrelated with met itself. Below half a year the season is
        # confounded with the trend, so no score is given.
        span = float((self._cal_basis or {}).get("span_days", 0.0))
        if span >= _SEASON_MIN_DAYS and X_met_raw.shape[1] > 0:
            tau_v = _annual_phase(pd.DatetimeIndex(df_v.index))
            R_lat = S - S_fact
            rc_season = float(
                np.mean(
                    [_season_rc(R_lat[:, j], X_met_raw, tau_v, folds) for j in range(S.shape[1])]
                )
            )
        else:
            rc_season = float("nan")

        raw_rho, lat_rho = (
            _mk(raw_sp, "interaction_rho_lb_raw"),
            _mk(lat_dim, "interaction_rho_lb_raw"),
        )
        return {
            "raw_audit": raw_sp,
            "latent_audit": lat_dim,
            "separability_gain": {
                "mean_rho_lb_raw": raw_rho,
                "mean_rho_lb_latent": lat_rho,
                "rho_lb_reduction": float(raw_rho - lat_rho)
                if np.isfinite(raw_rho)
                else float("nan"),
                "mean_rc_raw": _mk(raw_sp, "rc_score_linear"),
                "mean_rc_latent": _mk(lat_dim, "rc_score_linear"),
                "mean_w2_raw": _mk(raw_sp, "interaction_w2_lb_raw"),
                "mean_w2_latent": _mk(lat_dim, "interaction_w2_lb_raw"),
                "mean_rc_season_latent": rc_season,
                "mean_rc_nonlinear_latent": _mk(lat_dim, "rc_score_nonlinear")
                if nonlinear
                else float("nan"),
            },
        }

    def operating_window(
        self,
        df: pd.DataFrame,
        *,
        horizons: Sequence[int] = (1, 6, 12, 24, 48, 72),
        max_rc: float = 0.10,
        max_rho_lb: float = 0.15,
    ) -> pd.DataFrame:
        """Audit predictive accuracy and factual separability across rollout lead horizons."""
        self._require_fitted()
        df_v, Yv = self._finite_subset(_ensure_datetime_frame(df), self._species, self._met_cols)
        n, idx_v = len(df_v), pd.DatetimeIndex(df_v.index)
        X_met, X_met_raw = self._build_met_features(df_v, fit_state=False)
        met_names = self._audit_met_names(df_v)
        base_lat, met_lat = self._predict_latent_components(
            self._calendar_basis(pd.DatetimeIndex(df_v.index)), X_met, X_met_raw
        )
        S_fact = base_lat + met_lat
        R_lat = self.encode(Yv) - S_fact
        rows = []
        for h_raw in horizons:
            h = int(h_raw)
            if h < 1 or h >= n - 15:
                continue
            origin, target = _lagged_pairs(idx_v, h)
            if len(target) <= 15:
                continue
            yf, yo, Xm_h = (
                self.decode(S_fact[target] + (self._phi**h)[None, :] * R_lat[origin])[:, 0],
                Yv[target, 0],
                X_met_raw[target],
            )
            mse, var_y = float(np.mean((yo - yf) ** 2)), float(np.var(yo))
            audit_h = (
                counterfactual_separability_audit(
                    yo,
                    yf,
                    Xm_h,
                    folds=_day_interleaved_folds(len(yo), block_len=24, n_splits=3, embargo=6),
                    nonlinear=False,
                    met_names=met_names,
                    n_boot=0,
                    seed=self.config.seed,
                )
                if Xm_h.shape[1] > 0
                else {}
            )
            rc, rho_raw = (
                float(audit_h.get("rc_score_linear", 0.0)),
                float(audit_h.get("interaction_rho_lb_raw", 0.0)),
            )
            rows.append(
                {
                    "horizon": h,
                    "n_obs": len(yo),
                    "rmse": float(np.sqrt(mse)),
                    "r2": float(1.0 - mse / var_y) if var_y > 1e-12 else float("nan"),
                    "rc_score_linear": rc,
                    "interaction_rho_lb_raw": rho_raw,
                    "interaction_rho_lb_log": float(audit_h.get("interaction_rho_lb_log", 0.0)),
                    "separable": bool(
                        np.isfinite(rc)
                        and rc <= max_rc
                        and np.isfinite(rho_raw)
                        and rho_raw <= max_rho_lb
                    ),
                }
            )
        return pd.DataFrame(
            rows,
            columns=[
                "horizon",
                "n_obs",
                "rmse",
                "r2",
                "rc_score_linear",
                "interaction_rho_lb_raw",
                "interaction_rho_lb_log",
                "separable",
            ],
        )

    def _format_norm_cols(
        self,
        Y_arr: np.ndarray,
        mean_phys: np.ndarray,
        Y_fact: np.ndarray,
        q_arrays: dict[float, np.ndarray],
        quantiles: Sequence[float] | None,
    ) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for j, sp in enumerate(self._species):
            pref = "" if len(self._species) == 1 else f"{sp}_"
            out[f"{pref}observed"], out[f"{pref}normalised"], out[f"{pref}factual"] = (
                Y_arr[:, j],
                mean_phys[:, j],
                Y_fact[:, j],
            )
            for q in quantiles or ():
                qf = float(q)
                out[f"{pref}q{int(round(1000 * qf)):03d}"] = q_arrays[qf][:, j]
        return out

    def normalise(
        self,
        df: pd.DataFrame,
        *,
        n_samples: int = 100,
        paired: bool = True,
        pool_df: pd.DataFrame | None = None,
        quantiles: Sequence[float] | None = None,
        seed: int | None = None,
        method: str = "auto",
        n_quad: int = 64,
    ) -> WorldModelNormaliseResult:
        """De-weather all modeled species via exact quantile quadrature or Monte Carlo resampling.

        ``normalised`` is the fitted calendar level with the weather averaged out, and the
        ``qNNN`` columns are the weather's spread around it. ``paired=True`` (the default)
        adds ``paired`` and ``paired_qNNN``: the same average with the hour's own residual,
        observation minus factual, put back. A change the calendar terms cannot follow, such
        as a lockdown, is in that residual, so read an event from ``paired``.

        Pool rows with a missing met covariate are not drawn. An hour whose own met is
        missing gets NaN for ``factual`` and ``paired``, which both need that hour's
        weather; ``normalised`` stays defined. ``metadata["missing_met_fraction"]`` gives
        their share.
        """
        self._require_fitted()
        method_norm = str(method).strip().lower()
        if method_norm not in {"auto", "mc", "exact"}:
            raise ValueError(f"`method` must be 'auto', 'exact', or 'mc', got {method!r}.")
        df_s = _ensure_datetime_frame(df)
        n, m_dim = len(df_s), len(self._species)
        pool_src = (
            df_s
            if pool_df is None
            else (
                _ensure_datetime_frame(pool_df)
                if (isinstance(pool_df.index, pd.DatetimeIndex) or "date" in pool_df.columns)
                else pool_df
            )
        )
        pool_src = self._complete_pool(pool_src)

        Y_arr = df_s[self._species].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        fin_y = np.all(np.isfinite(Y_arr), axis=1)
        base_lat, met_fact = self._predict_latent_components(
            self._calendar_basis(pd.DatetimeIndex(df_s.index)),
            *self._build_met_features(df_s, fit_state=False),
        )
        S_fact = base_lat + met_fact
        # An hour whose own weather is missing has no known weather effect to replace:
        # its factual value and its disturbance (observed minus factual) are unknown.
        no_met = ~self._met_observed(df_s)
        S_fact[no_met] = np.nan
        Y_fact = self.decode(S_fact)
        S_obs = np.full_like(S_fact, np.nan)
        if np.any(fin_y):
            S_obs[fin_y] = self.encode(Y_arr[fin_y])
        season = self._season_on
        if season:
            # g(W', tau) depends on the target hour's season: the pool's weather is
            # evaluated at each row's own phase, not at the phase it was observed in.
            pool_parts = self._pool_parts(pool_src)
            tau_rows = self._frame_phase(df_s)
            met_pool = pool_parts[0]
        else:
            _, met_pool = self._predict_latent_components(
                np.zeros((len(pool_src), self._n_cal), dtype=float),
                *self._build_met_features(pool_src, fit_state=False),
            )
        resid_lat = S_obs - S_fact

        # Decoding is linear in the warped coordinates under mix_then_warp, so the
        # mean only needs each coordinate's marginal and is exact. Quantiles of a
        # mixed species need the joint law, and only Monte Carlo has that.
        mixed_q = m_dim > 1 and self._coord_order == "mix_then_warp" and bool(quantiles)
        can_exact = self.config.backend != "torch" and not mixed_q
        if method_norm == "auto":
            method_norm = "exact" if can_exact else "mc"

        if method_norm == "exact" and self.config.backend == "torch":
            raise _UnsupportedIntegration(
                "`method='exact'` is not supported for backend='torch'; use method='mc'."
            )
        if method_norm == "exact" and mixed_q:
            raise _UnsupportedIntegration(
                "`method='exact'` gives quantiles only for one species or coord_order='warp_then_mix': "
                "under mix_then_warp a species' quantile needs the joint law of the mixed coordinates. "
                "Use method='mc', or drop `quantiles` (the mean is exact)."
            )
        ns_meta = max(4, int(n_quad)) if method_norm == "exact" else max(2, int(n_samples))

        def integrate(paired: bool) -> tuple[np.ndarray, dict[float, np.ndarray], float]:
            """Mean, quantiles and below-background share, with or without the hour's residual."""
            anchor_lat = (base_lat + resid_lat) if paired else base_lat
            q_arrays: dict[float, np.ndarray] = {}
            mean_phys: np.ndarray
            if method_norm == "exact":
                nq = max(4, int(n_quad))
                valid_a, quad_u = (
                    np.all(np.isfinite(anchor_lat), axis=1),
                    (np.arange(nq, dtype=float) + 0.5) / float(nq),
                )
                mean_phys = np.full((n, m_dim), np.nan, dtype=float)
                for q in quantiles or ():
                    q_arrays[float(q)] = np.full((n, m_dim), np.nan, dtype=float)
                bg_vec = (
                    self._bg_offset
                    if self._bg_offset.size == m_dim
                    else np.zeros(m_dim, dtype=float)
                )

                def _exact(sel: np.ndarray, met_pool: np.ndarray) -> None:
                    if self._coord_order == "mix_then_warp":
                        w_sign, bg0 = float(self._W_inv[0, 0]), float(bg_vec[0])
                        z_a, z_pool = (
                            anchor_lat * self._z_sd[None, :] + self._z_mu[None, :],
                            met_pool * self._z_sd[None, :],
                        )
                        z_p = z_pool[:, 0]
                        # E[Y_j] = sum_k Winv[j, k] * E[psi_k^-1(z_a,k + g_k(W'))] + bg_j:
                        # one-dimensional quadrature per coordinate, then the linear unmixing.
                        warped_cols = []
                        for k in range(m_dim):
                            nodes_k = _empirical_quad_nodes(z_pool[:, k], quad_u)
                            dec_k, _ = _inv_shifted_power_checked(
                                (z_a[sel, k : k + 1] + nodes_k[None, :]).ravel(),
                                float(self._gammas[k]),
                            )
                            warped_cols.append(np.mean(dec_k.reshape(-1, len(nodes_k)), axis=1))
                        warped_mean = np.column_stack(warped_cols)
                        mean_phys[sel] = warped_mean @ self._W_inv.T + bg_vec[None, :]
                        if quantiles:
                            z_sorted = np.sort(z_p[np.isfinite(z_p)])
                            for q in quantiles:
                                qf = float(q)
                                lo_v, hi_v, alpha = _interp_sorted_q(
                                    z_sorted, qf if w_sign >= 0 else 1.0 - qf
                                )
                                c_lo = self._apply_power_decode(z_a[sel, 0:1] + lo_v)[:, 0]
                                c_hi = (
                                    c_lo
                                    if hi_v == lo_v
                                    else self._apply_power_decode(z_a[sel, 0:1] + hi_v)[:, 0]
                                )
                                q_arrays[qf][sel, 0] = (
                                    (1.0 - alpha) * c_lo + alpha * c_hi
                                ) * w_sign + bg0
                    else:
                        zn_a, zn_p = anchor_lat @ self._W_inv.T, met_pool @ self._W_inv.T
                        mean_cols = []
                        for j in range(m_dim):
                            nodes_j = _empirical_quad_nodes(zn_p[:, j], quad_u)
                            z_j = (zn_a[sel, j : j + 1] + nodes_j[None, :]) * float(
                                self._z_sd[j]
                            ) + float(self._z_mu[j])
                            dec_j, _ = _inv_shifted_power_checked(
                                z_j.ravel(), float(self._gammas[j])
                            )
                            mean_cols.append(
                                np.mean(dec_j.reshape(-1, len(nodes_j)), axis=1) + float(bg_vec[j])
                            )
                        mean_phys[sel] = np.column_stack(mean_cols)
                        if quantiles:
                            zn_sorted = [
                                np.sort(zn_p[np.isfinite(zn_p[:, j]), j]) for j in range(m_dim)
                            ]
                            for q in quantiles:
                                qf = float(q)
                                lo_d, hi_d, al = (
                                    np.array(x)
                                    for x in zip(
                                        *(_interp_sorted_q(zn_sorted[j], qf) for j in range(m_dim)),
                                        strict=True,
                                    )
                                )
                                y_lo = self._apply_power_decode(
                                    (zn_a[sel] + lo_d[None, :]) * self._z_sd[None, :]
                                    + self._z_mu[None, :]
                                )
                                y_hi = self._apply_power_decode(
                                    (zn_a[sel] + hi_d[None, :]) * self._z_sd[None, :]
                                    + self._z_mu[None, :]
                                )
                                q_arrays[qf][sel] = (
                                    (1.0 - al[None, :]) * y_lo
                                    + al[None, :] * y_hi
                                    + bg_vec[None, :]
                                )

                if season:
                    bin_idx, centres = _phase_bins(tau_rows)
                    for b_i in np.unique(bin_idx[valid_a]):
                        _exact(
                            valid_a & (bin_idx == b_i),
                            self._at_phase(pool_parts, float(centres[b_i])),
                        )
                elif np.any(valid_a):
                    _exact(valid_a, met_pool)
            else:
                rng = np.random.default_rng(self.config.seed if seed is None else int(seed))
                ns = max(2, int(n_samples))
                draws = np.full((ns, n, m_dim), np.nan, dtype=float)
                for k in range(ns):
                    if season:
                        ids = rng.integers(0, len(pool_parts[0]), size=n)
                        S_cf = base_lat + self._at_phase(
                            (pool_parts[0][ids], pool_parts[1][ids], pool_parts[2][ids]), tau_rows
                        )
                    else:
                        S_cf = base_lat + met_pool[rng.integers(0, len(pool_src), size=n)]
                    if paired:
                        S_k = S_cf + resid_lat
                        vk = np.all(np.isfinite(S_k), axis=1)
                        if np.any(vk):
                            draws[k, vk] = self.decode(S_k[vk])
                    else:
                        draws[k] = self.decode(S_cf)
                mean_phys = np.nanmean(draws, axis=0)
                for q in quantiles or ():
                    qf = float(q)
                    q_arrays[qf] = np.column_stack(
                        [np.nanquantile(draws[:, :, j], qf, axis=0) for j in range(m_dim)]
                    )

            below_bg = 0.0
            if paired:
                short = self.shortfall(Y_arr)
                carried = np.where(np.isfinite(short), short, 0.0)
                mean_phys = mean_phys + carried
                if self._has_bg() or self._nonneg_targets:
                    mean_phys = np.where(np.isnan(mean_phys), np.nan, np.maximum(0.0, mean_phys))
                for qf in q_arrays:
                    q_arrays[qf] = q_arrays[qf] + carried
                    if self._has_bg() or self._nonneg_targets:
                        q_arrays[qf] = np.where(
                            np.isnan(q_arrays[qf]), np.nan, np.maximum(0.0, q_arrays[qf])
                        )
                below_bg = (
                    float(np.mean(np.any(carried < 0.0, axis=1)[fin_y])) if np.any(fin_y) else 0.0
                )
            return mean_phys, q_arrays, below_bg

        mean_phys, q_arrays, below_bg = integrate(False)
        columns = self._format_norm_cols(Y_arr, mean_phys, Y_fact, q_arrays, quantiles)
        if paired:
            pair_phys, pair_q, below_bg = integrate(True)
            for j, sp in enumerate(self._species):
                pref = "" if m_dim == 1 else f"{sp}_"
                columns[f"{pref}paired"] = pair_phys[:, j]
                for qf, arr in pair_q.items():
                    columns[f"{pref}paired_q{int(round(1000 * qf)):03d}"] = arr[:, j]

        audit_res = self.audit(df_s)
        return WorldModelNormaliseResult(
            df=pd.DataFrame(
                columns,
                index=df_s.index,
            ),
            species=list(self._species),
            latent_audit=audit_res["latent_audit"],
            raw_audit=audit_res["raw_audit"],
            separability_gain=audit_res["separability_gain"],
            metadata={
                **self.fit_metadata_,
                "n_samples": ns_meta,
                "paired": bool(paired),
                "method": method_norm,
                "below_background_fraction": below_bg,
                "missing_met_fraction": float(np.mean(no_met)) if n else 0.0,
                "met_season": "on" if season else "off",
            },
        )

    def sample_normalised_draws(
        self,
        df: pd.DataFrame,
        *,
        n_samples: int,
        pool_df: pd.DataFrame | None = None,
        seed: int = 0,
    ) -> np.ndarray:
        """Return ``(n_samples, n_unique_dates)`` common-random-number counterfactual draws (species 0)."""
        self._require_fitted()
        df_s = _ensure_datetime_frame(df)
        n = len(df_s)
        pool_src = (
            df_s
            if pool_df is None
            else (
                _ensure_datetime_frame(pool_df)
                if (isinstance(pool_df.index, pd.DatetimeIndex) or "date" in pool_df.columns)
                else pool_df
            )
        )
        pool_src = self._complete_pool(pool_src)
        base_lat, _ = self._predict_latent_components(
            self._calendar_basis(pd.DatetimeIndex(df_s.index)),
            *self._build_met_features(df_s, fit_state=False),
        )
        season = self._season_on
        if season:
            pool_parts = self._pool_parts(pool_src)
            tau_rows = self._frame_phase(df_s)
            n_pool = len(pool_parts[0])
        else:
            _, met_pool = self._predict_latent_components(
                np.zeros((len(pool_src), self._n_cal), dtype=float),
                *self._build_met_features(pool_src, fit_state=False),
            )
            n_pool = len(pool_src)
        ns = max(1, int(n_samples))
        rng = np.random.default_rng(int(seed))
        draws = np.empty((ns, n), dtype=float)
        for k in range(ns):
            ids = rng.integers(0, n_pool, size=n)
            if season:
                S_cf = base_lat + self._at_phase(
                    (pool_parts[0][ids], pool_parts[1][ids], pool_parts[2][ids]), tau_rows
                )
            else:
                S_cf = base_lat + met_pool[ids]
            y_cf = self.decode(S_cf)[:, 0]
            if self._has_bg() or self._nonneg_targets:
                y_cf = np.where(np.isnan(y_cf), np.nan, np.maximum(0.0, y_cf))
            draws[k] = y_cf
        idx_dt = pd.DatetimeIndex(df_s.index)
        if idx_dt.is_unique and idx_dt.is_monotonic_increasing:
            return draws
        wide = pd.DataFrame(draws.T, index=idx_dt).groupby(level=0).mean().sort_index()
        return wide.to_numpy(dtype=float).T

    def counterfactual_rollout(
        self,
        df: pd.DataFrame,
        *,
        start: str | pd.Timestamp,
        end: str | pd.Timestamp,
        weather_scenario: pd.DataFrame | None = None,
        met_shifts: Mapping[str, float | tuple[str, float]] | None = None,
        disturbance_scale: float = 1.0,
        species_scale: Mapping[str, float] | None = None,
        ar_carryover: bool = True,
        n_boot: int = 0,
        block_hours: int = 24,
        seed: int | None = None,
    ) -> TrajectoryRolloutResult:
        """Execute a trajectory-level What-If rollout over ``[start, end]``.

        The counterfactual latent state is
        ``base + g(W_cf) + disturbance_scale * R``, where ``R`` is the hour's
        realised disturbance.

        A ``weather_scenario`` whose DatetimeIndex shares any hour with the window
        is aligned by time, and the hours it does not cover give NaN. One that
        shares none (another year's weather, or no DatetimeIndex) is read row by
        row from its first row.

        ``species_scale`` multiplies a species' *excess over background* in
        physical space, ``bg + f * (Y - bg)``. That is exact for any power
        ``gamma``. A latent shift computed at the fitted values is exact only in
        log coordinates; at ``gamma = 1`` it was 34% off and could go negative.

        The hour's below-background deficit (:meth:`shortfall`) is part of its
        disturbance. It is carried at ``disturbance_scale`` and is not scaled.

        With ``n_boot > 0``, ``counterfactual_p10/p90`` is the predictive band
        for a *fresh* disturbance under the scenario's weather. The realised
        disturbance ``disturbance_scale * R`` is replaced by block-bootstrap
        training residuals, not added to them, because adding both would
        double-count it. When the AR(1) carry-over is used, each residual is
        shrunk to the conditional scale ``sqrt(1 - phi^(2k))``.
        """
        self._require_fitted()
        df_s = _ensure_datetime_frame(df)
        idx = pd.DatetimeIndex(df_s.index)
        ep_s, ep_e = _align_timestamp(start, idx), _align_timestamp(end, idx)
        if ep_e < ep_s:
            raise ValueError(f"`end` ({ep_e}) precedes `start` ({ep_s}).")
        ep_mask = np.asarray((idx >= ep_s) & (idx <= ep_e), dtype=bool)
        if not np.any(ep_mask):
            raise ValueError("No timestamps fall inside the requested rollout window.")

        df_ep = df_s.iloc[ep_mask].copy()
        n_ep = len(df_ep)
        Y_ep = df_ep[self._species].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        X_cal_ep = self._calendar_basis(pd.DatetimeIndex(df_ep.index))
        df_met_cf = df_ep[self._met_cols].copy()
        if weather_scenario is not None:
            ep_dti = pd.DatetimeIndex(df_ep.index)
            w_idx = weather_scenario.index
            if isinstance(w_idx, pd.DatetimeIndex) and w_idx.isin(ep_dti).any():
                src = weather_scenario.loc[~w_idx.duplicated()].reindex(ep_dti)
                n_gap = int((~ep_dti.isin(w_idx)).sum())
                if n_gap:
                    warnings.warn(
                        f"`weather_scenario` does not cover {n_gap} of the window's {n_ep} "
                        "timestamps; the counterfactual is NaN there.",
                        UserWarning,
                        stacklevel=2,
                    )
            elif len(weather_scenario) >= n_ep:
                src = weather_scenario.iloc[:n_ep]
            else:
                raise ValueError("`weather_scenario` must overlap or match rollout length.")
            for c in self._met_cols:
                if c in src.columns:
                    df_met_cf[c] = pd.to_numeric(src[c], errors="coerce").to_numpy(dtype=float)
        for col, spec in (met_shifts or {}).items():
            if col not in df_met_cf.columns:
                raise KeyError(f"Shift column {col!r} not in met_cols {self._met_cols}.")
            cur = pd.to_numeric(df_met_cf[col], errors="coerce").to_numpy(dtype=float)
            if isinstance(spec, tuple):
                op, val = spec
                if op not in ("*", "+"):
                    raise ValueError(f"Unsupported met shift op {op!r}; expected '*' or '+'.")
                df_met_cf[col] = cur * float(val) if op == "*" else cur + float(val)
            else:
                df_met_cf[col] = cur + float(spec)

        base_ep, met_fact_ep = self._predict_latent_components(
            X_cal_ep, *self._build_met_features(df_ep, fit_state=False)
        )
        S_fact_ep = base_ep + met_fact_ep
        S_fact_ep[~self._met_observed(df_ep)] = np.nan  # no disturbance without the hour's weather
        R_ep = self.encode(Y_ep) - S_fact_ep
        kappa = float(disturbance_scale)
        short_ep = np.nan_to_num(self.shortfall(Y_ep), nan=0.0)
        _, met_cf_ep = self._predict_latent_components(
            X_cal_ep, *self._build_met_features(df_met_cf, fit_state=False)
        )
        bad_met_cf = ~self._met_observed(df_met_cf)
        S_cf_ep = (
            (base_ep + met_cf_ep) if abs(kappa) <= 1e-12 else (base_ep + met_cf_ep + kappa * R_ep)
        )
        S_fresh_ep = base_ep + met_cf_ep  # the state a fresh disturbance is added to
        if np.any(bad_met_cf):
            S_cf_ep[bad_met_cf] = np.nan
            S_fresh_ep[bad_met_cf] = np.nan
        boot_scale = np.ones((n_ep, len(self._species)), dtype=float)

        pre_mask = np.asarray(idx < ep_s, dtype=bool)
        if ar_carryover and abs(kappa) < 1e-9 and np.any(pre_mask):
            df_pre, Y_pre = self._finite_subset(
                df_s.iloc[pre_mask].tail(24), self._species, self._met_cols
            )
            if len(df_pre) > 0:
                b_pre, m_pre = self._predict_latent_components(
                    self._calendar_basis(pd.DatetimeIndex(df_pre.index)),
                    *self._build_met_features(df_pre, fit_state=False),
                )
                r_tail = self.encode(Y_pre) - (b_pre + m_pre)
                r0 = np.mean(r_tail[-min(6, len(r_tail)) :], axis=0)
                steps: np.ndarray = np.arange(1, n_ep + 1, dtype=float)
                if (step := _record_step(idx)) is not None:
                    # Steps since the last observed disturbance, gaps counted.
                    steps = np.asarray((df_ep.index - df_pre.index[-1]) / step, dtype=float)
                for j, phi_j in enumerate(self._phi):
                    if phi_j >= self.config.carryover_min_phi:
                        carry = r0[j] * (phi_j**steps)
                        S_cf_ep[:, j] += carry
                        S_fresh_ep[:, j] += carry
                        boot_scale[:, j] = np.sqrt(np.maximum(1.0 - phi_j ** (2.0 * steps), 0.0))

        scale_idx: dict[int, float] = {}
        for sp, fac in (species_scale or {}).items():
            if sp not in self._species:
                raise KeyError(f"Species {sp!r} not in modeled species {self._species}.")
            scale_idx[self._species.index(sp)] = float(fac)
        bg_vec = (
            self._bg_offset
            if self._bg_offset.size == len(self._species)
            else np.zeros(len(self._species), dtype=float)
        )

        def _scale_species(Y_dec: np.ndarray) -> np.ndarray:
            if not scale_idx:
                return Y_dec
            out = Y_dec.copy()
            for j, fac in scale_idx.items():
                out[..., j] = np.maximum(0.0, bg_vec[j] + fac * (Y_dec[..., j] - bg_vec[j]))
            return out

        Y_cf_ep = self.decode(S_cf_ep)
        clamp_frac = float(self._last_decode_clamp_fraction)
        short_term = np.zeros_like(Y_cf_ep) if abs(kappa) <= 1e-12 else kappa * short_ep
        Y_cf_ep = _scale_species(Y_cf_ep) + short_term
        clamp_nonneg = self._has_bg() or self._nonneg_targets or bool(scale_idx)
        if clamp_nonneg:
            Y_cf_ep = np.where(np.isnan(Y_cf_ep), np.nan, np.maximum(0.0, Y_cf_ep))
        if np.any(bad_met_cf):
            Y_cf_ep[bad_met_cf] = np.nan
        p10_df = p90_df = None
        if int(n_boot) > 0 and len(self._train_resid_centered) >= 4:
            n_tr, m_dim = self._train_resid_centered.shape
            tr_short = (
                self._train_shortfall
                if self._train_shortfall.shape == (n_tr, m_dim)
                else np.zeros((n_tr, m_dim), dtype=float)
            )
            b_len = max(1, min(int(block_hours), n_tr // 2))
            rng_b = np.random.default_rng(self.config.seed if seed is None else int(seed))
            nb, n_blocks, offsets = (
                max(10, int(n_boot)),
                int(np.ceil(n_ep / b_len)),
                np.arange(b_len)[None, :],
            )
            boot = np.empty((nb, n_ep, m_dim), dtype=float)
            for bi in range(nb):
                draw_idx = (
                    rng_b.integers(0, n_tr - b_len + 1, size=n_blocks)[:, None] + offsets
                ).ravel()[:n_ep]
                r_star = self._train_resid_centered[draw_idx]
                s_star = tr_short[draw_idx]
                b_val = _scale_species(self.decode(S_fresh_ep + boot_scale * r_star)) + (
                    boot_scale * s_star
                )
                if clamp_nonneg:
                    b_val = np.where(np.isnan(b_val), np.nan, np.maximum(0.0, b_val))
                if np.any(bad_met_cf):
                    b_val[bad_met_cf] = np.nan
                boot[bi] = b_val
            p10_df = pd.DataFrame(
                np.nanquantile(boot, 0.10, axis=0), index=df_ep.index, columns=self._species
            )
            p90_df = pd.DataFrame(
                np.nanquantile(boot, 0.90, axis=0), index=df_ep.index, columns=self._species
            )

        actual_df, cf_df = (
            pd.DataFrame(Y_ep, index=df_ep.index, columns=self._species),
            pd.DataFrame(Y_cf_ep, index=df_ep.index, columns=self._species),
        )
        # The certificate runs the nonlinear audit too: a met x met interaction
        # the additive head missed is invisible to the linear RC. Also audit
        # counterfactual meteorology support (range + multivariate kNN) so OOD
        # extrapolation scenarios cannot inherit an in-sample reliable pass.
        gain, primary = self.audit(df_s, nonlinear=True)["separability_gain"], self._species[0]
        scenario_active = (weather_scenario is not None) or bool(met_shifts)
        cf_supp: dict[str, Any] = (
            support_audit(df_met_cf, df_s, self._met_cols)
            if self._met_cols
            else {"per_col": {}, "support_fraction": 1.0, "extrapolation_rate": 0.0}
        )
        train_range = self._met_design_state.get("train_range")
        per_col_supp: Mapping[str, Any] = cf_supp.get("per_col", {})
        per_col_range: dict[str, float] = {}
        for col in self._met_cols:
            if col.lower().removesuffix("_era5") in _DIRECTIONS or not (
                isinstance(train_range, Mapping) and col in train_range
            ):
                per_col_range[col] = float(per_col_supp.get(col, float("nan")))
            else:
                lo_v, hi_v = float(train_range[col][0]), float(train_range[col][1])
                c_vals = pd.to_numeric(df_met_cf[col], errors="coerce").to_numpy(dtype=float)
                fin_c = c_vals[np.isfinite(c_vals)]
                per_col_range[col] = (
                    float(np.mean((fin_c >= lo_v - 1e-10) & (fin_c <= hi_v + 1e-10)))
                    if fin_c.size > 0
                    else float("nan")
                )
        out_of_range_cols = [
            col for col, frac in per_col_range.items() if np.isfinite(frac) and frac < 1.0 - 1e-12
        ]
        fin_fracs = [frac for frac in per_col_range.values() if np.isfinite(frac)]
        scenario_support_fraction = float(np.mean(fin_fracs)) if fin_fracs else 1.0
        scenario_extrapolation_rate = (
            float(cf_supp.get("extrapolation_rate", float("nan"))) if self._met_cols else 0.0
        )
        joint_ood = False
        if (
            scenario_active
            and self._met_cols
            and len(df_s) > len(df_ep)
            and np.isfinite(scenario_extrapolation_rate)
        ):
            fact_supp = support_audit(df_ep[self._met_cols], df_s, self._met_cols)
            fact_extrap = float(fact_supp.get("extrapolation_rate", float("nan")))
            joint_ood = bool(
                scenario_extrapolation_rate > 0.20
                and (
                    not np.isfinite(fact_extrap)
                    or (scenario_extrapolation_rate - fact_extrap) > 0.10
                )
            )
        scenario_in_support = bool((not out_of_range_cols) and (not joint_ood))
        model_separable = bool(
            np.isfinite(gain["mean_rc_latent"])
            and gain["mean_rc_latent"] <= 0.12
            and gain["mean_rho_lb_latent"] <= 0.20
            and not (gain["mean_rc_season_latent"] > _SEASON_RC_MAX)
            and not (gain["mean_rc_nonlinear_latent"] > _NONLINEAR_RC_MAX)
        )
        m_act, m_cf = float(actual_df[primary].mean()), float(cf_df[primary].mean())
        return TrajectoryRolloutResult(
            start=pd.Timestamp(df_ep.index[0]),
            end=pd.Timestamp(df_ep.index[-1]),
            species=list(self._species),
            actual=actual_df,
            counterfactual=cf_df,
            difference=actual_df - cf_df,
            latent_disturbance=pd.DataFrame(
                R_ep, index=df_ep.index, columns=[f"latent_{j}" for j in range(len(self._species))]
            ),
            separability_certificate={
                "latent_rc_score": gain["mean_rc_latent"],
                "latent_rho_lb": gain["mean_rho_lb_latent"],
                "raw_rho_lb": gain["mean_rho_lb_raw"],
                "rho_lb_reduction": gain["rho_lb_reduction"],
                "latent_rc_season": gain["mean_rc_season_latent"],
                "latent_rc_nonlinear": gain["mean_rc_nonlinear_latent"],
                "model_separable": model_separable,
                "scenario_in_support": scenario_in_support,
                "scenario_support_fraction": scenario_support_fraction,
                "scenario_extrapolation_rate": scenario_extrapolation_rate,
                "scenario_out_of_range_cols": out_of_range_cols,
                "reliable": bool(model_separable and scenario_in_support),
            },
            summary_metrics={
                "primary_species": primary,
                "n_steps": int(n_ep),
                "mean_actual": m_act,
                "mean_counterfactual": m_cf,
                "mean_diff": float(m_act - m_cf),
                "pct_change": float(100.0 * (m_cf - m_act) / max(abs(m_act), 1e-12)),
                "peak_actual": float(actual_df[primary].max()),
                "peak_counterfactual": float(cf_df[primary].max()),
                "decode_clamp_fraction": clamp_frac,
            },
            counterfactual_p10=p10_df,
            counterfactual_p90=p90_df,
        )

    def save(self, path: str | Path) -> Path:
        """Persist a fitted separable world model to a gzip-compressed JSON file."""
        self._require_fitted()
        if self.config.backend == "torch" or self.config.met_head == "tree":
            raise NotImplementedError(
                f"JSON persistence supports pure-NumPy/GAM/linear/poly heads only (got backend={self.config.backend!r}, met_head={self.config.met_head!r})."
            )
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_d = {**self.config.__dict__, "alphas": list(self.config.alphas)}
        if isinstance(cfg_d.get("background"), Mapping):
            cfg_d["background"] = dict(cfg_d["background"])
        payload: dict[str, Any] = {
            "version": 1,
            "config": cfg_d,
            "species": self._species,
            "met_cols": self._met_cols,
            "coord_order": self._coord_order,
            "met_design_state": _met_state_serde(self._met_design_state, encode=True),
            "n_cal": int(self._n_cal),
            "calendar_basis": _calendar_basis_serde(self._cal_basis, encode=True),
            "fit_metadata": self.fit_metadata_,
            "season_met": bool(self._season_on),
            "met_inter_on": bool(self._inter_on),
            "met_tensor_on": bool(self._tensor_on),
            "nonneg_targets": bool(self._nonneg_targets),
            **{k: getattr(self, a).tolist() for k, a in _ARRAY_FIELDS},
        }
        with gzip.open(out_path, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh, allow_nan=False)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> SeparableWorldModel:
        """Reload a fitted :class:`SeparableWorldModel` saved with :meth:`save`."""
        with gzip.open(Path(path), "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        if int(payload.get("version", -1)) != 1:
            raise ValueError(f"Unsupported world model archive version: {payload.get('version')!r}")
        model = cls(
            WorldModelConfig(
                **{
                    **payload["config"],
                    "alphas": tuple(float(a) for a in payload["config"]["alphas"]),
                }
            )
        )
        model._species, model._met_cols = (
            [str(s) for s in payload["species"]],
            [str(c) for c in payload["met_cols"]],
        )
        model._coord_order, model._n_cal = str(payload["coord_order"]), int(payload["n_cal"])
        model._met_design_state = _met_state_serde(payload["met_design_state"], encode=False)
        model._cal_basis = _calendar_basis_serde(payload.get("calendar_basis"), encode=False)
        model.fit_metadata_ = dict(payload.get("fit_metadata", {}))
        model._season_on = bool(payload.get("season_met", False))
        model._inter_on = bool(payload.get("met_inter_on", model.config.met_interactions is True))
        model._tensor_on = bool(
            payload.get("met_tensor_on", model.config.met_interactions == "tensor")
        )
        for k, a in _ARRAY_FIELDS:
            if k == "bg_offset":
                raw_v = payload.get(k, [0.0] * len(model._species))
            elif k == "train_shortfall":
                raw_v = payload.get(
                    k, np.zeros_like(model._train_resid_centered, dtype=float).tolist()
                )
            else:
                raw_v = payload[k]
            setattr(model, a, np.asarray(raw_v, dtype=float))
        # Archives written before the flag was stored clamp at zero, as they always have.
        model._nonneg_targets = bool(payload.get("nonneg_targets", True))
        model._is_fitted = True
        return model


def fit_world_model(
    df: pd.DataFrame,
    target_cols: str | Sequence[str],
    met_cols: Sequence[str],
    *,
    config: WorldModelConfig | None = None,
    **kwargs: Any,
) -> SeparableWorldModel:
    """Convenience constructor fitting :class:`SeparableWorldModel`."""
    return SeparableWorldModel(config=config, **kwargs).fit(df, target_cols, met_cols)
