"""Hierarchical multi-site World Model decomposing regional plumes and local sources."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ._common import _align_timestamp, _extract_unit_frame
from .latent_wm import SeparableWorldModel, WorldModelConfig

__all__ = [
    "MultisiteDecompositionResult",
    "MultisiteWorldModel",
    "fit_multisite_world_model",
    "regional_contribution_from_inversion",
]

_INVERSION_META_COLS = frozenset(
    ("site", "date", "observed", "predicted", "background", "transport_total", "residual")
)


@dataclass
class MultisiteDecompositionResult:
    """Outputs of hierarchical regional + local decomposition across a station network.

    The factor model runs on each site's de-weathered series *minus its own
    mean*. ``regional_component`` and ``local_component`` are therefore
    centered anomalies (up to the small location resistance of Huber IRLS when
    station spikes are one-sided). The level of regional transport is folded
    into each site's mean together with the level of its local sources, and
    the anomalies alone cannot tell the two apart.
    """

    observed: pd.DataFrame
    deweathered: pd.DataFrame
    regional_component: pd.DataFrame
    local_component: pd.DataFrame
    regional_factors: pd.DataFrame
    site_loadings: pd.DataFrame
    variance_explained: pd.DataFrame
    diagnostics: dict[str, Any] = field(default_factory=dict)


class MultisiteWorldModel:
    """Hierarchical multi-station atmospheric World Model."""

    def __init__(
        self, *, n_regional_factors: int = 1, config: WorldModelConfig | None = None, **kwargs: Any
    ) -> None:
        self.n_regional_factors = max(1, int(n_regional_factors))
        self.config = WorldModelConfig(
            **{**(config.__dict__ if config is not None else {}), **kwargs}
        )
        self._sites: list[str] = []
        self._site_models: dict[str, SeparableWorldModel] = {}
        self._decomp: MultisiteDecompositionResult | None = None
        self._local_scales: dict[str, float] = {}
        self._local_medians: dict[str, float] = {}

    def _require_fitted(self) -> MultisiteDecompositionResult:
        if self._decomp is None:
            raise RuntimeError("MultisiteWorldModel must be fitted via .fit() first.")
        return self._decomp

    def fit(
        self,
        df: pd.DataFrame,
        *,
        date_col: str = "date",
        unit_col: str = "ID",
        outcome_col: str = "value",
        met_cols: Sequence[str],
        n_samples: int = 60,
        method: str = "auto",
    ) -> MultisiteWorldModel:
        """Fit per-site world models and extract shared regional transport factors."""
        for col in (date_col, unit_col, outcome_col):
            if col not in df.columns:
                raise KeyError(f"Column {col!r} not found in DataFrame.")
        work = df.copy()
        work[date_col] = pd.to_datetime(work[date_col])
        work = work[work[unit_col].notna()]
        work[unit_col] = work[unit_col].astype(str)  # sites are named by string throughout
        sites = [str(u) for u in work[unit_col].unique()]
        if len(sites) < 2:
            raise ValueError("MultisiteWorldModel requires at least 2 stations.")
        mcols = [c for c in met_cols if c in work.columns]
        obs_map, dew_map, models = {}, {}, {}
        common_idx: pd.DatetimeIndex | None = None
        for s in sites:
            sub = _extract_unit_frame(work, unit_col, s, date_col)
            if len(sub) < 20:
                continue
            wm = SeparableWorldModel(self.config).fit(sub, outcome_col, mcols)
            norm = wm.normalise(
                sub, n_samples=n_samples, paired=True, seed=self.config.seed, method=method
            )
            idx_s = pd.DatetimeIndex(sub.index)
            obs_map[s] = pd.Series(
                pd.to_numeric(sub[outcome_col], errors="coerce").to_numpy(dtype=float),
                index=idx_s,
                name=s,
            )
            dew_map[s] = pd.Series(
                norm.df["normalised"].to_numpy(dtype=float),
                index=pd.DatetimeIndex(norm.df.index),
                name=s,
            )
            models[s] = wm
            common_idx = (
                idx_s if common_idx is None else pd.DatetimeIndex(common_idx.intersection(idx_s))
            )

        valid_sites = list(models)
        if len(valid_sites) < 2 or common_idx is None or len(common_idx) < 20:
            raise ValueError("Insufficient overlapping stations/timestamps for multisite fit.")
        common_idx = common_idx.sort_values()
        obs_df = pd.DataFrame(
            {s: obs_map[s].reindex(common_idx) for s in valid_sites}, index=common_idx
        )
        dew_df = pd.DataFrame(
            {s: dew_map[s].reindex(common_idx) for s in valid_sites}, index=common_idx
        )

        D = dew_df.to_numpy(dtype=float)
        obs_mask = np.isfinite(D)
        fin_rows = np.all(obs_mask, axis=1)
        D_clean = D[fin_rows]
        if len(D_clean) < 10:
            raise ValueError("Fewer than 10 finite aligned rows across sites.")
        site_means = np.mean(D_clean, axis=0, keepdims=True)
        D_diff = D - site_means
        D_anom_clean = D_clean - site_means
        D_fill = np.where(obs_mask, D_diff, 0.0)
        obs_w = obs_mask.astype(float)
        any_obs = np.any(obs_mask, axis=1)

        k = min(self.n_regional_factors, len(valid_sites) - 1, len(D_anom_clean) - 1)
        _, s_vals, Vt = np.linalg.svd(D_anom_clean, full_matrices=False)
        tot_var = float(np.sum(s_vals**2))
        ev_df = pd.DataFrame(
            [
                {
                    "factor": f"regional_{i + 1}",
                    "singular_value": float(s_vals[i]),
                    "variance_ratio": float(s_vals[i] ** 2 / tot_var) if tot_var > 1e-12 else 0.0,
                }
                for i in range(k)
            ]
        )

        V_k, eye_k = Vt[:k, :], 1e-6 * np.eye(k, dtype=float)
        F_all = np.full((len(D), k), np.nan, dtype=float)
        for t in range(len(D)):
            if any_obs[t]:
                Vw0 = V_k * obs_w[t][None, :]
                F_all[t] = np.linalg.solve(Vw0 @ V_k.T + eye_k, Vw0 @ D_fill[t])
        for _ in range(6):
            R_cur = np.where(any_obs[:, None], F_all @ V_k, 0.0)
            E_mat = D_fill - R_cur
            for t in range(len(D)):
                if not any_obs[t]:
                    continue
                m_t = obs_mask[t]
                e_obs = E_mat[t, m_t]
                med_t = float(np.median(e_obs))
                sc_t = max(1.4826 * float(np.median(np.abs(e_obs - med_t))), 1e-3)
                abs_e = np.abs(E_mat[t])
                hw_t = obs_w[t] * np.where(
                    abs_e <= 1.345 * sc_t, 1.0, (1.345 * sc_t) / np.maximum(abs_e, 1e-8)
                )
                Vw = V_k * hw_t[None, :]
                F_all[t] = np.linalg.solve(Vw @ V_k.T + eye_k, Vw @ D_fill[t])
        R_comp = np.where(any_obs[:, None], F_all @ V_k, np.nan)
        L_comp = np.where(obs_mask, D_diff - R_comp, np.nan)

        fcols = [f"regional_{i + 1}" for i in range(k)]
        self._sites, self._site_models, self._local_scales, self._local_medians = (
            valid_sites,
            models,
            {},
            {},
        )
        for j, s in enumerate(valid_sites):
            col_l = L_comp[obs_mask[:, j], j]
            med = float(np.median(col_l)) if col_l.size else 0.0
            self._local_medians[s] = med
            self._local_scales[s] = (
                max(1.4826 * float(np.median(np.abs(col_l - med))), float(np.std(col_l)), 1e-6)
                if col_l.size
                else 1.0
            )

        self._decomp = MultisiteDecompositionResult(
            observed=obs_df,
            deweathered=dew_df,
            regional_component=pd.DataFrame(R_comp, index=common_idx, columns=valid_sites),
            local_component=pd.DataFrame(L_comp, index=common_idx, columns=valid_sites),
            regional_factors=pd.DataFrame(F_all, index=common_idx, columns=fcols),
            site_loadings=pd.DataFrame(V_k.T, index=valid_sites, columns=fcols),
            variance_explained=ev_df,
            diagnostics={
                "n_sites": len(valid_sites),
                "skipped_sites": [s for s in sites if s not in models],
                "n_timestamps": len(common_idx),
                "n_regional_factors": int(k),
                "total_regional_variance_ratio": float(ev_df["variance_ratio"].sum()),
            },
        )
        return self

    def decompose(self) -> MultisiteDecompositionResult:
        """Return regional and local network decomposition."""
        return self._require_fitted()

    def local_anomaly_scores(self) -> pd.DataFrame:
        """Return standardized z-scores of site-local residuals."""
        dec = self._require_fitted()
        return pd.DataFrame(
            {
                s: np.abs(dec.local_component[s].to_numpy(dtype=float) - self._local_medians[s])
                / self._local_scales[s]
                for s in self._sites
            },
            index=dec.local_component.index,
        )

    def regional_what_if(
        self,
        site: str,
        *,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
        regional_scale: float = 0.0,
        regional_level: float | str | pd.Series | None = None,
        regional_contribution: pd.Series | None = None,
    ) -> pd.DataFrame:
        """Reconstruct a station's trajectory with regional transport scaled by ``regional_scale``.

        The regional component is a zero-mean anomaly (see
        :class:`MultisiteDecompositionResult`). Its level is not identified
        from the network, so the counterfactual has to be told what it is.

        * ``regional_level=None`` scales only the *fluctuations* of regional
          transport. ``difference`` then averages to about zero over a long
          window, however much regional transport the site actually receives.
        * A float, or a Series on the record's timestamps, gives the level of
          regional transport at the site, for example from a regional
          background station. The counterfactual removes
          ``(1 - regional_scale) * (regional_level + regional_component)``.
        * ``"network_floor"`` takes the level as the time-mean of the lowest
          de-weathered site at each hour. This is the urban-increment
          assumption (Lenschow et al., 2001): the least-polluted station sees
          regional transport and nothing local. Where that station has local
          sources of its own, the floor over-states the regional level by
          their size; conversely, across many noisy background sites the
          hourly minimum carries a negative extreme-value residual bias.

        * ``regional_contribution`` is a Series on the record's timestamps that
          gives the site's whole regional contribution, level and fluctuation
          together. It typically comes from a source-receptor inversion, via
          :func:`regional_contribution_from_inversion`. That is the one
          physically identified route: the network's anomalies carry no level,
          while back-trajectory footprints times fitted regional emissions do.
          The counterfactual is then
          ``observed - (1 - regional_scale) * regional_contribution``, and the
          factor model's anomaly is not added, which would count the
          fluctuation twice. The argument cannot be combined with
          ``regional_level``.

        ``attrs["removes"]`` records what was removed: ``"fluctuation"``,
        ``"level_and_fluctuation"`` or ``"transport_contribution"``.
        """
        dec = self._require_fitted()
        if site not in self._sites:
            raise KeyError(f"Site {site!r} not in fitted network {self._sites}.")
        idx = pd.DatetimeIndex(dec.observed.index)
        mask = np.ones(len(idx), dtype=bool)
        if start is not None:
            mask &= np.asarray(idx >= _align_timestamp(start, idx), dtype=bool)
        if end is not None:
            mask &= np.asarray(idx <= _align_timestamp(end, idx), dtype=bool)
        if not np.any(mask):
            raise ValueError("No timestamps inside requested regional_what_if window.")
        act, reg = (
            dec.observed.loc[mask, site].to_numpy(dtype=float),
            dec.regional_component.loc[mask, site].to_numpy(dtype=float),
        )
        local = dec.local_component.loc[mask, site].to_numpy(dtype=float)
        if regional_contribution is not None:
            if regional_level is not None:
                raise ValueError("give regional_level or regional_contribution, not both")
            contrib = (
                pd.to_numeric(pd.Series(regional_contribution), errors="coerce")
                .groupby(level=0)
                .mean()
                .reindex(idx[mask])
                .to_numpy(dtype=float)
            )
            if not np.isfinite(contrib).any():
                raise ValueError("regional_contribution shares no timestamps with the window.")
            cf = np.maximum(0.0, act - (1.0 - float(regional_scale)) * contrib)
            out = pd.DataFrame(
                {
                    "actual": act,
                    "counterfactual": cf,
                    "difference": act - cf,
                    "regional_component": reg,
                    "regional_contribution": contrib,
                    "local_component": local,
                },
                index=idx[mask],
            )
            out.attrs["removes"] = "transport_contribution"
            return out
        if regional_level is None:
            level = np.zeros(len(act))
        elif isinstance(regional_level, str):
            if regional_level != "network_floor":
                raise ValueError(
                    f"regional_level must be None, a number, a Series or 'network_floor', got {regional_level!r}"
                )
            floor = dec.deweathered.min(axis=1, skipna=False)
            level = np.full(len(act), float(np.nanmean(floor.to_numpy(dtype=float))))
        elif isinstance(regional_level, pd.Series):
            level = (
                pd.to_numeric(regional_level, errors="coerce")
                .reindex(idx[mask])
                .to_numpy(dtype=float)
            )
            if not np.isfinite(level).any():
                raise ValueError("regional_level Series shares no timestamps with the window.")
        else:
            level = np.full(len(act), float(regional_level))
        cf = np.maximum(0.0, act - (1.0 - float(regional_scale)) * (level + reg))
        out = pd.DataFrame(
            {
                "actual": act,
                "counterfactual": cf,
                "difference": act - cf,
                "regional_component": reg,
                "regional_level": level,
                "local_component": local,
            },
            index=idx[mask],
        )
        out.attrs["removes"] = "fluctuation" if regional_level is None else "level_and_fluctuation"
        return out


def fit_multisite_world_model(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    unit_col: str = "ID",
    outcome_col: str = "value",
    met_cols: Sequence[str],
    n_regional_factors: int = 1,
    config: WorldModelConfig | None = None,
    **kwargs: Any,
) -> MultisiteWorldModel:
    """Convenience constructor fitting :class:`MultisiteWorldModel`."""
    return MultisiteWorldModel(n_regional_factors=n_regional_factors, config=config, **kwargs).fit(
        df, date_col=date_col, unit_col=unit_col, outcome_col=outcome_col, met_cols=met_cols
    )


def regional_contribution_from_inversion(
    inversion: Any,
    site: str,
    *,
    local_regions: Sequence[str] = (),
    regions: Sequence[str] | None = None,
    include_background: bool = False,
) -> pd.Series:
    """A site's regional transport contribution from a multisite footprint inversion.

    ``inversion`` is the result of
    :func:`normet.analysis.transport.invert_multisite_footprints`. Each of its
    contribution columns is ``F[t, s, r] * beta_r``: the site's footprint over
    region ``r`` times the region's fitted emission intensity.

    The regional contribution sums those columns over ``regions``, or over every
    region but ``local_regions`` (the region the site itself sits in). The
    per-site intercept is the unexplained baseline. It is added only with
    ``include_background=True``. Pass the result to
    :meth:`MultisiteWorldModel.regional_what_if` as ``regional_contribution``.
    """
    contrib = getattr(inversion, "contributions", None)
    if not isinstance(contrib, pd.DataFrame) or "site" not in contrib.columns:
        raise TypeError("expected a MultisiteInversionResult (with a `contributions` frame)")
    sub = contrib.loc[contrib["site"].astype(str) == str(site)]
    if sub.empty:
        raise KeyError(f"site {site!r} is not in the inversion")
    region_cols = [c for c in contrib.columns if c not in _INVERSION_META_COLS]
    use = (
        [str(r) for r in regions]
        if regions is not None
        else [c for c in region_cols if c not in {str(r) for r in local_regions}]
    )
    if missing := [c for c in use if c not in region_cols]:
        raise KeyError(f"regions not in the inversion: {missing}; it has {region_cols}")
    total = sub[use].sum(axis=1).to_numpy(dtype=float) if use else np.zeros(len(sub))
    if include_background:
        total = total + sub["background"].to_numpy(dtype=float)
    return pd.Series(total, index=pd.DatetimeIndex(sub["date"]), name=f"regional_{site}")
