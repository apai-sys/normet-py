# src/normet/analysis/uncertainty.py
"""Two-way orthogonal uncertainty decomposition across weather draws and model seeds."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError
from ..model.predict import ml_predict
from ..model.train import train_model
from ..utils._config import DEFAULT_SEED
from ..utils.logging import get_logger
from ..utils.prepare import compute_duan_smearing, log1p_target, prepare_data
from ..viz import style as S
from ..viz.style import styled
from .normalise import (
    _by_date,
    _compute_paired_series,
    _resolve_paired_mode,
    normalise,
)

log = get_logger(__name__)
__all__ = ["UncDecomposition", "decompose_uncertainty"]


@dataclass
class UncDecomposition:
    """Per-date two-way variance attribution across weather draws, model seeds, and interaction."""

    var_weather: np.ndarray
    var_model: np.ndarray
    var_interaction: np.ndarray
    var_total: np.ndarray
    index: pd.Index
    target: str
    n_models: int
    n_weather_draws: int
    seed: int
    notes: list[str] = field(default_factory=list)
    estimate: str = "level"

    def _pct(self, part: np.ndarray, total: np.ndarray | None = None) -> np.ndarray:
        denom = self.var_total if total is None else total
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(denom > 0, part / np.where(denom > 0, denom, 1.0), np.nan)

    def _ems_components(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unbiased two-way random-effects ANOVA variance components at estimator scale."""
        n_m, n_j = int(self.n_models), int(self.n_weather_draws)
        if n_m >= 2 and n_j >= 2:
            ms_inter = (n_m * n_j / ((n_m - 1) * (n_j - 1))) * self.var_interaction
            ms_model = (n_m * n_j / (n_m - 1)) * self.var_model
            ms_weather = (n_m * n_j / (n_j - 1)) * self.var_weather
            s2_i = np.maximum(ms_inter, 0.0)
            s2_m = np.maximum((ms_model - ms_inter) / n_j, 0.0)
            s2_w = np.maximum((ms_weather - ms_inter) / n_m, 0.0)
            return s2_w / n_j, s2_m, s2_i / n_j
        return self.var_weather / max(n_j, 1), self.var_model, self.var_interaction / max(n_j, 1)

    def _scaled(self, scale: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if scale not in ("draw", "estimator"):
            raise ValueError(f"`scale` must be 'draw' or 'estimator', got {scale!r}.")
        if scale == "estimator":
            vw, vm, vi = self._ems_components()
            return vw, vm, vi, vw + vm + vi
        return self.var_weather, self.var_model, self.var_interaction, self.var_total

    @property
    def pct_weather(self) -> np.ndarray:
        return self._pct(self.var_weather)

    @property
    def pct_model(self) -> np.ndarray:
        return self._pct(self.var_model)

    @property
    def pct_interaction(self) -> np.ndarray:
        return self._pct(self.var_interaction)

    @property
    def var_weather_mc(self) -> np.ndarray:
        return self._ems_components()[0]

    @property
    def var_model_est(self) -> np.ndarray:
        return self._ems_components()[1]

    @property
    def var_interaction_mc(self) -> np.ndarray:
        return self._ems_components()[2]

    @property
    def var_estimator_total(self) -> np.ndarray:
        vw, vm, vi = self._ems_components()
        return vw + vm + vi

    @property
    def pct_weather_mc(self) -> np.ndarray:
        return self._pct(self.var_weather_mc, self.var_estimator_total)

    @property
    def pct_model_est(self) -> np.ndarray:
        return self._pct(self.var_model_est, self.var_estimator_total)

    @property
    def pct_interaction_mc(self) -> np.ndarray:
        return self._pct(self.var_interaction_mc, self.var_estimator_total)

    def frame(self, *, scale: str = "draw") -> pd.DataFrame:
        """Per-date variance attribution as a DataFrame (``scale='draw'`` or ``'estimator'``)."""
        vw, vm, vi, vt = self._scaled(scale)
        keys = (
            ("weather_mc", "model_est", "interaction_mc", "estimator_total")
            if scale == "estimator"
            else ("weather", "model", "interaction", "total")
        )
        df = pd.DataFrame(
            {
                f"var_{keys[0]}": vw,
                f"var_{keys[1]}": vm,
                f"var_{keys[2]}": vi,
                f"var_{keys[3]}": vt,
                f"pct_{keys[0]}": self._pct(vw, vt),
                f"pct_{keys[1]}": self._pct(vm, vt),
                f"pct_{keys[2]}": self._pct(vi, vt),
            },
            index=self.index,
        )
        df.index.name = "date"
        return df

    def summary(self, *, scale: str = "draw") -> pd.DataFrame:
        """Per-source median variance and median share of total."""
        vw, vm, vi, vt = self._scaled(scale)
        labels = (
            ("weather_mc", "model", "interaction_mc")
            if scale == "estimator"
            else ("weather", "model", "interaction")
        )
        rows = [
            (lbl, float(np.nanmedian(v)), float(np.nanmedian(self._pct(v, vt))))
            for lbl, v in zip(labels, (vw, vm, vi), strict=True)
        ] + [("total", float(np.nanmedian(vt)), 1.0)]
        return pd.DataFrame(rows, columns=["source", "var_median", "pct_median"])

    @styled
    def plot(
        self,
        *,
        title: str | None = None,
        ylabel: str = "Variance (target units**2)",
        ax: Any | None = None,
        scale: str = "draw",
    ) -> Any:
        """Stacked per-date variance bands (weather, model, interaction)."""
        vw, vm, vi, vt = self._scaled(scale)
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 3), layout="constrained")
        labels = (
            ["weather_mc", "model", "interaction_mc"]
            if scale == "estimator"
            else ["weather", "model", "interaction"]
        )
        ax.stackplot(
            self.index,
            np.vstack([vw, vm, vi]),
            labels=labels,
            colors=[S.PALETTE[0], S.PALETTE[1], S.PALETTE[3]],
            alpha=0.85,
            lw=0,
        )
        S.line(ax, self.index, vt, color=S.INK, emphasis=False, lw=0.8, label="total")
        ax.set_title(title or "Uncertainty: where the spread comes from")
        ax.set_ylabel(ylabel)
        if isinstance(self.index, pd.DatetimeIndex):
            S.format_time_axis(ax)
        ax.margins(x=0)
        S.grid(ax)
        S.legend(ax, loc="upper right", ncols=2)
        return ax

    def __str__(self) -> str:
        med_w, med_m, med_i = (
            float(np.nanmedian(p)) for p in (self.pct_weather, self.pct_model, self.pct_interaction)
        )
        return (
            f"{self.target}: {len(self.index)} dates, {self.n_models} models x "
            f"{self.n_weather_draws} met draws | median spread share: "
            f"weather {100.0 * med_w:.0f}%, model {100.0 * med_m:.0f}%, interaction {100.0 * med_i:.0f}%"
        )


def _met_matrix(
    df: pd.DataFrame,
    model: object,
    covariates: list[str],
    variables_resample: list[str] | None,
    resample_df: pd.DataFrame | None,
    n_samples: int,
    seed: int,
    *,
    n_cores: int | None = None,
    log_transform: bool = False,
    back_transform: str = "geometric",
    stratify_by: str | Sequence[str] | None = None,
    conditional_k: int | None = None,
    conditional_on: Mapping[str, Any] | None = None,
    resample_pools: Mapping[str, pd.DataFrame] | None = None,
    sampling: str = "iid",
    block_hours: int | None = None,
) -> np.ndarray:
    """Common-random-number ``(n_samples, n_dates)`` matrix of per-draw predictions."""
    from ..world_model.latent_wm import SeparableWorldModel

    if isinstance(model, SeparableWorldModel):
        return model.sample_normalised_draws(
            df, n_samples=int(n_samples), pool_df=resample_df, seed=int(seed)
        )

    res = normalise(
        df,
        model,
        covariates=covariates,
        variables_resample=variables_resample,
        resample_df=resample_df,
        n_samples=n_samples,
        aggregate=False,
        seed=seed,
        n_cores=n_cores,
        verbose=False,
        log_transform=log_transform,
        back_transform=back_transform,
        stratify_by=stratify_by,
        conditional_k=conditional_k,
        conditional_on=conditional_on,
        resample_pools=resample_pools,
        sampling=sampling,
        block_hours=block_hours,
    )
    return res[[c for c in res.columns if c != "observed"]].to_numpy(dtype=float).T


def _decompose(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two-way orthogonal variance split of ``(n_models, n_samples, n_dates)`` matrix."""
    grand, per_model, per_draw = z.mean(axis=(0, 1)), z.mean(axis=1), z.mean(axis=0)
    var_model = np.mean((per_model - grand[None, :]) ** 2, axis=0)
    var_weather = np.mean((per_draw - grand[None, :]) ** 2, axis=0)
    inter = z - (per_model[:, None, :] + per_draw[None, :, :] - grand[None, None, :])
    return (
        var_weather,
        var_model,
        np.mean(inter**2, axis=(0, 1)),
        np.mean((z - grand[None, None, :]) ** 2, axis=(0, 1)),
    )


def decompose_uncertainty(
    df: pd.DataFrame,
    target: str,
    *,
    backend: str = "lightgbm",
    covariates: list[str] | None = None,
    variables_resample: list[str] | None = None,
    split_method: str = "ts",
    train_fraction: float = 0.75,
    model_config: dict[str, Any] | None = None,
    n_samples: int = 300,
    n_models: int = 10,
    seed: int = DEFAULT_SEED,
    n_cores: int | None = None,
    resample_df: pd.DataFrame | None = None,
    verbose: bool = False,
    log_transform: bool = False,
    back_transform: str = "geometric",
    stratify_by: str | Sequence[str] | None = None,
    conditional_k: int | None = None,
    conditional_on: Mapping[str, Any] | None = None,
    resample_pools: Mapping[str, pd.DataFrame] | None = None,
    sampling: str = "iid",
    block_hours: int | None = None,
    impute: str = "train_median",
    embargo: int = 0,
    estimate: str = "level",
    paired_mode: bool | str = "auto",
    bootstrap_train: bool = False,
) -> UncDecomposition:
    """Attribute de-weathered total variance orthogonally to weather draws, model form, and interaction."""
    if n_samples < 2:
        raise ConfigError(
            "`n_samples` must be at least 2: the weather factor needs a draw to vary."
        )
    if n_models < 2:
        raise ConfigError(
            "`n_models` must be at least 2: with one model there is no model-form variance to attribute."
        )
    if not covariates:
        raise ConfigError("`covariates` must be provided and non-empty.")
    if estimate not in ("level", "paired"):
        raise ConfigError(f"`estimate` must be 'level' or 'paired', got {estimate!r}.")

    pmode_eff: str | None = None
    if estimate == "paired":
        pmode_eff = _resolve_paired_mode(
            True if paired_mode == "auto" else paired_mode, log_transform=log_transform
        )
        if pmode_eff is None:
            raise ConfigError(
                "`estimate='paired'` requires an active `paired_mode` ('auto', True, 'additive', or 'multiplicative'); got False."
            )
    covariates = list(covariates)
    if model_config is None:
        model_config = {"n_trials": 6} if backend == "lightgbm" else {"time_budget": 20}

    logged_cols = set(df.attrs.get("_normet_log1p_cols", ()))
    df_in = df
    if log_transform and (target in logged_cols or "value" in logged_cols):
        df_in = df.copy()
        col_to_restore = target if target in df_in.columns else "value"
        df_in[col_to_restore] = np.expm1(
            pd.to_numeric(df_in[col_to_restore], errors="coerce").to_numpy(dtype=float)
        )
        rem = tuple(sorted(logged_cols - {str(target), "value"}))
        if rem:
            df_in.attrs["_normet_log1p_cols"] = rem
        else:
            df_in.attrs.pop("_normet_log1p_cols", None)

    df_prep = prepare_data(
        df=df_in,
        target=target,
        covariates=covariates,
        split_method=split_method,
        train_fraction=train_fraction,
        seed=seed,
        impute=impute,
        embargo=embargo,
    )
    dates_prep = df_prep["date"].to_numpy()
    date_index = pd.DatetimeIndex(np.sort(pd.unique(dates_prep)), name="date")
    is_log_geom = bool(log_transform and back_transform == "geometric")
    if log_transform:
        df_prep = log1p_target(df_prep)
    obs_by_date = (
        _by_date(
            df_prep["value"].to_numpy(dtype=float),
            dates_prep,
            log_scale=bool(log_transform),
            geometric=is_log_geom,
        )
        .reindex(date_index)
        .to_numpy(dtype=float)
    )
    member_seeds = [
        int(s)
        for s in np.random.default_rng([seed, 1]).choice(1_000_000, size=n_models, replace=False)
    ]
    log.info(
        "decompose_uncertainty: %d members x %d met draws on %d timestamps (seed=%d, estimate=%s)",
        n_models,
        n_samples,
        len(date_index),
        seed,
        estimate,
    )

    tr_mask = (
        (df_prep["set"] == "training").to_numpy(dtype=bool)
        if "set" in df_prep.columns and bool((df_prep["set"] == "training").any())
        else np.ones(len(df_prep), dtype=bool)
    )
    tr_positions = np.flatnonzero(tr_mask)
    non_tr_positions = np.flatnonzero(~tr_mask)
    boot_b_len = max(1, int(block_hours) if block_hours is not None else 24)
    Z: np.ndarray | None = None
    for i, ms in enumerate(member_seeds):
        if bootstrap_train and len(tr_positions) >= 2:
            rng_b = np.random.default_rng([seed, ms, 7919])
            n_tr = len(tr_positions)
            b_eff = min(boot_b_len, n_tr)
            n_blocks = (n_tr + b_eff - 1) // b_eff
            max_start = max(1, n_tr - b_eff + 1)
            starts = np.sort(rng_b.integers(0, max_start, size=n_blocks))
            offsets = np.arange(b_eff, dtype=np.int64)[None, :]
            boot_local = (starts[:, None] + offsets).ravel()[:n_tr]
            boot_idx = np.concatenate([tr_positions[boot_local], non_tr_positions])
            df_train_i = df_prep.iloc[boot_idx].reset_index(drop=True)
        else:
            df_train_i = df_prep
        model_i = train_model(
            df=df_train_i,
            target="value",
            backend=backend,
            covariates=covariates,
            model_config=model_config,
            seed=ms,
            n_cores=n_cores,
            verbose=verbose and i == 0,
        )
        norm_mat = _met_matrix(
            df_prep,
            model_i,
            covariates,
            variables_resample,
            resample_df,
            n_samples,
            seed,
            n_cores=n_cores,
            log_transform=log_transform,
            back_transform=back_transform,
            stratify_by=stratify_by,
            conditional_k=conditional_k,
            conditional_on=conditional_on,
            resample_pools=resample_pools,
            sampling=sampling,
            block_hours=block_hours,
        )
        if Z is None:
            if norm_mat.shape[1] != len(date_index) and norm_mat.shape[1] == len(df_prep):
                date_index = pd.DatetimeIndex(df_prep["date"])
            Z = np.empty((n_models, n_samples, norm_mat.shape[1]), dtype=float)
        if estimate == "paired":
            assert pmode_eff is not None
            pred_raw_i = np.asarray(ml_predict(model_i, df_prep, num_threads=n_cores), dtype=float)
            smear = (
                compute_duan_smearing(
                    df_prep["value"].to_numpy(dtype=float)[tr_mask], pred_raw_i[tr_mask]
                )
                if (log_transform and back_transform == "smearing")
                else 1.0
            )
            fact_orig_i = (
                _by_date(
                    pred_raw_i,
                    dates_prep,
                    log_scale=bool(log_transform),
                    geometric=is_log_geom,
                    smearing_factor=smear,
                )
                .reindex(date_index)
                .to_numpy(dtype=float)
            )
            Z[i] = _compute_paired_series(
                obs_by_date[None, :], fact_orig_i[None, :], norm_mat, mode=pmode_eff, floor=1e-6
            )
        else:
            Z[i] = norm_mat
        (log.info if verbose else log.debug)("member %d/%d done", i + 1, n_models)

    assert Z is not None
    var_weather, var_model, var_interaction, var_total = _decompose(Z)
    notes = [
        "Each source's variance is a two-way main effect; 'interaction' is what the models do not share about a met draw (a residual, not an independent draw).",
        "Shares are medians across the record; a single extreme day cannot re-weight them.",
        "All members share the same n_samples met resamples (common random numbers), so the total per-date variance equals the three summands exactly, to floating point.",
        "Call frame(scale='estimator') / summary(scale='estimator') for the unbiased EMS estimator-scale attribution dividing single-draw weather variance by n_samples.",
    ]
    if estimate == "paired":
        notes.append(
            f"Paired action-contrast decomposition (paired_mode={pmode_eff!r}): decomposes per-timestamp weather adjustments anchored at each observation, cancelling shared offset bias across weather draws."
        )
    return UncDecomposition(
        var_weather=var_weather,
        var_model=var_model,
        var_interaction=var_interaction,
        var_total=var_total,
        index=date_index,
        target=target,
        n_models=n_models,
        n_weather_draws=n_samples,
        seed=seed,
        notes=notes,
        estimate=estimate,
    )
