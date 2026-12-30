"""Configuration, result dataclasses, and basis/serde helpers for :mod:`normet.world_model.latent_wm`."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError
from ..utils._config import DEFAULT_SEED
from ._common import _ridge_fit, _ridge_predict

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
