"""Separable latent atmospheric world model for counterfactual de-weathering."""

from __future__ import annotations

import gzip
import json
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from . import _wm_rollout, _wm_torch
from ._common import (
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
from ._wm_types import (
    _ARRAY_FIELDS as _ARRAY_FIELDS,
)
from ._wm_types import (
    _INTER_FVU_GAIN as _INTER_FVU_GAIN,
)
from ._wm_types import (
    _NONLINEAR_RC_MAX as _NONLINEAR_RC_MAX,
)
from ._wm_types import (
    _SEASON_BINS as _SEASON_BINS,
)
from ._wm_types import (
    _SEASON_FVU_GAIN as _SEASON_FVU_GAIN,
)
from ._wm_types import (
    _SEASON_MIN_DAYS as _SEASON_MIN_DAYS,
)
from ._wm_types import (
    _SEASON_RC_MAX as _SEASON_RC_MAX,
)
from ._wm_types import (
    _TENSOR_MAX_VARS as _TENSOR_MAX_VARS,
)
from ._wm_types import (
    _TENSOR_MIN_SUPPORT as _TENSOR_MIN_SUPPORT,
)
from ._wm_types import (
    TrajectoryRolloutResult as TrajectoryRolloutResult,
)
from ._wm_types import (
    WorldModelConfig as WorldModelConfig,
)
from ._wm_types import (
    WorldModelNormaliseResult as WorldModelNormaliseResult,
)
from ._wm_types import (
    _annual_phase as _annual_phase,
)
from ._wm_types import (
    _calendar_basis_serde as _calendar_basis_serde,
)
from ._wm_types import (
    _empirical_quad_nodes as _empirical_quad_nodes,
)
from ._wm_types import (
    _interp_sorted_q as _interp_sorted_q,
)
from ._wm_types import (
    _lagged_pairs as _lagged_pairs,
)
from ._wm_types import (
    _lu_matrix as _lu_matrix,
)
from ._wm_types import (
    _met_state_serde as _met_state_serde,
)
from ._wm_types import (
    _phase_bins as _phase_bins,
)
from ._wm_types import (
    _record_step as _record_step,
)
from ._wm_types import (
    _season_design as _season_design,
)
from ._wm_types import (
    _season_rc as _season_rc,
)
from ._wm_types import (
    _tensor_products as _tensor_products,
)
from ._wm_types import (
    _UnsupportedIntegration as _UnsupportedIntegration,
)

__all__ = [
    "WorldModelConfig",
    "WorldModelNormaliseResult",
    "TrajectoryRolloutResult",
    "SeparableWorldModel",
    "fit_world_model",
]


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
        _wm_torch.fit_torch(self, Y, X_cal, X_met)

    def _predict_latent_torch(
        self, X_cal: np.ndarray, X_met: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        return _wm_torch.predict_latent_torch(self, X_cal, X_met)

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
        return _wm_rollout.quadrature_mean(self, anchor, effect, n_quad, phase=phase)

    def _audit_met_names(self, df: pd.DataFrame) -> list[str]:
        """Include derived physical coordinates in the same order as the raw matrix."""
        return _wm_rollout._audit_met_names(self, df)

    def _format_norm_cols(
        self,
        Y_arr: np.ndarray,
        mean_phys: np.ndarray,
        Y_fact: np.ndarray,
        q_arrays: dict[float, np.ndarray],
        quantiles: Sequence[float] | None,
    ) -> dict[str, np.ndarray]:
        return _wm_rollout._format_norm_cols(self, Y_arr, mean_phys, Y_fact, q_arrays, quantiles)

    def audit(self, df: pd.DataFrame, *, nonlinear: bool = False) -> dict[str, Any]:
        """Run factual separability audit in raw vs learned latent coordinates."""
        return _wm_rollout.audit(self, df, nonlinear=nonlinear)

    def operating_window(
        self,
        df: pd.DataFrame,
        *,
        horizons: Sequence[int] = (1, 6, 12, 24, 48, 72),
        max_rc: float = 0.10,
        max_rho_lb: float = 0.15,
    ) -> pd.DataFrame:
        """Audit predictive accuracy and factual separability across rollout lead horizons."""
        return _wm_rollout.operating_window(
            self, df, horizons=horizons, max_rc=max_rc, max_rho_lb=max_rho_lb
        )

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
        """De-weather all modeled species via exact quantile quadrature or Monte Carlo resampling."""
        return _wm_rollout.normalise(
            self,
            df,
            n_samples=n_samples,
            paired=paired,
            pool_df=pool_df,
            quantiles=quantiles,
            seed=seed,
            method=method,
            n_quad=n_quad,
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
        return _wm_rollout.sample_normalised_draws(
            self, df, n_samples=n_samples, pool_df=pool_df, seed=seed
        )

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
        """Execute a trajectory-level What-If rollout over ``[start, end]``."""
        return _wm_rollout.counterfactual_rollout(
            self,
            df,
            start=start,
            end=end,
            weather_scenario=weather_scenario,
            met_shifts=met_shifts,
            disturbance_scale=disturbance_scale,
            species_scale=species_scale,
            ar_carryover=ar_carryover,
            n_boot=n_boot,
            block_hours=block_hours,
            seed=seed,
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
