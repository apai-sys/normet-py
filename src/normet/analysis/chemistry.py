# src/normet/analysis/chemistry.py
"""Photochemical conservation and chemical-regime-conditioned deweathering."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError, DataError
from ..model.predict import ml_predict
from ..model.train import build_model, train_model
from ..utils._config import DEFAULT_SEED, resolve_workers
from ..utils.cv import blocked_time_cv
from ..utils.features import extract_features
from ..utils.prepare import prepare_data, process_date
from .normalise import (
    _CROSSFIT_DEFAULT_EMBARGO,
    _back_transform_values,
    _compute_paired_series,
    _geom_back,
    _is_time_feature,
    _prepare_cv_base,
    _prepare_cv_fold,
    crossfit_normalise,
    dml_normalise,
    normalise,
)

__all__ = [
    "ConservedOxResult",
    "RegimeConditionedResult",
    "normalise_ox_invariant",
    "normalise_regime_conditioned",
    "ox_conservation_error",
]

_MOLAR_MASS: dict[str, float] = {"O3": 48.0000, "NO2": 46.0055, "NO": 30.0061}


@dataclass
class ConservedOxResult:
    """Output of :func:`normalise_ox_invariant` with mass constituent sums and molar closure error.

    ``species`` holds each species in the input unit. ``Ox_*`` and ``NOx_*`` are the sums
    of their constituents in that unit. In ``ppb`` those sums are the molar totals. In
    ``ug_m3`` each species keeps its own molar mass, so ``NOx_*`` = NO + NO2 by mass. That
    is not the conserved quantity: titration turns 30 g of NO into 46 g of NO2. It is also
    not the regulatory figure. With NO present in ``ug_m3``, ``NOx_as_NO2_observed`` and
    ``NOx_as_NO2_normalised`` give NOx "as NO2" (NO2 + NO * 46.0055/30.0061), the convention
    of UK AURN and EEA NOx data. It is 46.0055 times the molar total, so it is conserved,
    and it exceeds the mass sum by 0.53 * NO.
    """

    species: pd.DataFrame
    ox_result: pd.DataFrame
    nox_result: pd.DataFrame
    titration_reallocation: pd.Series
    unit: str
    method: str
    conservation_max_err: float


def _molar_scale(unit: str) -> dict[str, float]:
    """Per-species divisor turning concentration columns into moles (``ug_m3`` -> mol m^-3, ``ppb`` -> 1)."""
    if unit == "ug_m3":
        return {name: mass * 1e6 for name, mass in _MOLAR_MASS.items()}
    if unit == "ppb":
        return {name: 1.0 for name in _MOLAR_MASS}
    raise ConfigError(f"`unit` must be 'ug_m3' or 'ppb', got {unit!r}.")


def ox_conservation_error(
    species: pd.DataFrame,
    *,
    unit: str = "ug_m3",
    ox_mol: np.ndarray | pd.Series | None = None,
    nox_mol: np.ndarray | pd.Series | None = None,
) -> float:
    """Largest absolute violation of the molar O_x = O_3 + NO_2 and NO_x = NO + NO_2 laws."""
    mw = _molar_scale(unit)
    missing = [c for c in ("O3_normalised", "NO2_normalised") if c not in species.columns]
    if missing:
        raise DataError(
            f"`species` is missing the column(s) {missing}; expected the frame `normalise_ox_invariant` returns."
        )

    o3_mass = species["O3_normalised"].to_numpy(dtype=float)
    no2_mass = species["NO2_normalised"].to_numpy(dtype=float)
    o3_moles, no2_moles = o3_mass / mw["O3"], no2_mass / mw["NO2"]
    no_moles = (
        species["NO_normalised"].to_numpy(dtype=float) / mw["NO"]
        if "NO_normalised" in species.columns
        else None
    )

    residuals: list[np.ndarray] = []
    if "Ox_normalised" in species.columns:
        residuals.append(
            (species["Ox_normalised"].to_numpy(dtype=float) - (o3_mass + no2_mass)) / mw["O3"]
        )
    if "NOx_normalised" in species.columns and no_moles is not None:
        residuals.append(
            (
                species["NOx_normalised"].to_numpy(dtype=float)
                - (no2_mass + species["NO_normalised"].to_numpy(dtype=float))
            )
            / mw["NO2"]
        )
    if ox_mol is not None:
        residuals.append(o3_moles + no2_moles - np.asarray(ox_mol, dtype=float))
    if nox_mol is not None:
        residuals.append(
            (no2_moles if no_moles is None else no2_moles + no_moles)
            - np.asarray(nox_mol, dtype=float)
        )

    worst = np.nan
    for residual in residuals:
        finite = np.abs(residual[np.isfinite(residual)])
        if finite.size:
            worst = float(finite.max()) if np.isnan(worst) else max(worst, float(finite.max()))
    return float(worst)


@dataclass
class RegimeConditionedResult:
    """Output of :func:`normalise_regime_conditioned`."""

    normalised: pd.DataFrame
    precursors: pd.DataFrame
    precursor_regime_effect: pd.Series
    method: str
    target: str
    precursor_names: list[str]


def _deweather_series(
    df: pd.DataFrame,
    target_col: str,
    *,
    covariates: list[str],
    variables_resample: list[str] | None,
    method: str,
    backend: str,
    model_config: dict[str, Any] | None,
    cutoff_days: float,
    n_splits: int,
    embargo: int,
    n_samples: int,
    log_transform: bool,
    use_paired: bool,
    seed: int,
    n_cores: int | None,
    verbose: bool,
    icn_estimator: Any = None,
    icn_design: Any = None,
    icn_pipeline: Any = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Deweather one scalar column and return ``(result_df, aligned_estimate_series)``."""
    if method == "icn":
        from ..foundation import ChronosEstimator, ICNDesign, normalise_in_context, to_indexed_frame

        keep_cols = list(
            dict.fromkeys([c for c in ("date", target_col, *covariates) if c in df.columns])
        )
        indexed = to_indexed_frame(df[keep_cols])
        est = (
            icn_estimator
            if icn_estimator is not None
            else ChronosEstimator(met_covariates=covariates)
        )
        if icn_design is not None:
            design = icn_design
        else:
            min_ctx = (
                min(336, max(48, len(indexed) // 4))
                if len(indexed) <= int(getattr(est, "context_length", 2048)) + 336
                else None
            )
            design = ICNDesign.v1(log_transform=bool(log_transform), seed=seed, min_context=min_ctx)
        icn_res = normalise_in_context(
            est,
            indexed,
            target_col,
            design=design,
            pipeline=icn_pipeline,
            met_features=list(variables_resample) if variables_resample is not None else None,
            schema="normet",
        )
        res = icn_res.to_normet_frame("level", include_factual=True)
        res["paired"] = icn_res.paired.reindex(res.index).to_numpy(dtype=float)
    elif method == "world_model" or str(backend).lower() == "world_model":
        from ..world_model.latent_wm import WorldModelConfig, fit_world_model
        from .normalise import _world_model_met_cols

        met_cols = _world_model_met_cols(df, covariates, variables_resample)
        wm_kwargs = {**(model_config or {}), "seed": int((model_config or {}).get("seed", seed))}
        wm = fit_world_model(df, [target_col], met_cols, config=WorldModelConfig(**wm_kwargs))
        res = wm.normalise(df, paired=bool(use_paired), method="auto").to_normet_frame(target_col)
    elif method in ("dml", "crossfit"):
        common: dict[str, Any] = {
            "target": target_col,
            "covariates": covariates,
            "variables_resample": variables_resample,
            "backend": backend,
            "model_config": model_config,
            "n_splits": n_splits,
            "embargo": embargo,
            "paired": "log_ratio" if log_transform else "additive",
            "n_samples": n_samples,
            "log_transform": log_transform,
            "sampling": "balanced",
            "seed": seed,
            "n_cores": n_cores,
            "verbose": verbose,
        }
        res = (
            dml_normalise(df, cutoff_days=cutoff_days, compute_oof_metrics=False, **common)
            if method == "dml"
            else crossfit_normalise(df, **common)
        ).normalised
    else:
        df_prep, mdl = build_model(
            df,
            target=target_col,
            backend=backend,
            covariates=covariates,
            model_config=model_config,
            seed=seed,
            n_cores=n_cores,
            verbose=verbose,
            log_transform=bool(log_transform),
        )
        res = normalise(
            df_prep,
            mdl,
            covariates=covariates,
            variables_resample=variables_resample,
            n_samples=n_samples,
            paired="log_ratio" if log_transform else True,
            sampling="balanced",
            seed=seed,
            n_cores=n_cores,
            verbose=verbose,
            log_transform=bool(log_transform),
        )
    col = "paired" if (use_paired and "paired" in res.columns) else "normalised"
    return res, res[col].astype(float)


def normalise_ox_invariant(
    df: pd.DataFrame,
    o3_col: str = "O3",
    no2_col: str = "NO2",
    *,
    no_col: str | None = "NO",
    covariates: Sequence[str],
    variables_resample: Sequence[str] | None = None,
    unit: str = "ug_m3",
    method: str = "dml",
    backend: str = "lightgbm",
    model_config: dict[str, Any] | None = None,
    cutoff_days: float = 30.0,
    n_splits: int = 5,
    embargo: int = _CROSSFIT_DEFAULT_EMBARGO,
    n_samples: int = 300,
    log_transform: bool = False,
    use_paired: bool = True,
    seed: int = DEFAULT_SEED,
    n_cores: int | None = None,
    verbose: bool = False,
    icn_estimator: Any = None,
    icn_design: Any = None,
    icn_pipeline: Any = None,
) -> ConservedOxResult:
    """Conserved O_x-NO_x photochemical coordinate deweathering with exact molar closure.

    With NO present, titration compares projected O3 with projected O3 at
    mean NOx. f_no2_normalised is the feasible molar fraction (zero for zero
    Ox), while f_no2_unprojected retains the model output. Without NO the
    zero titration column is a placeholder for an unavailable contrast.
    """
    if unit not in ("ug_m3", "ppb"):
        raise ConfigError(f"`unit` must be 'ug_m3' or 'ppb', got {unit!r}.")
    if method not in ("dml", "crossfit", "standard", "icn"):
        raise ConfigError(
            f"`method` must be 'dml', 'crossfit', 'standard', or 'icn', got {method!r}."
        )
    if not covariates:
        raise ConfigError("`covariates` must be non-empty.")

    work = df.copy()
    if "date" not in work.columns or not pd.api.types.is_datetime64_any_dtype(work["date"]):
        work = process_date(work)
    if "date" not in work.columns:
        raise DataError("`df` must contain a 'date' column or DatetimeIndex.")
    for req in (o3_col, no2_col):
        if req not in work.columns:
            raise DataError(f"Required species column {req!r} not found in `df`.")
    has_no = bool(no_col is not None and no_col in work.columns)

    cov_list = [str(c) for c in covariates]
    res_list = (
        [str(c) for c in variables_resample]
        if variables_resample is not None
        else [c for c in cov_list if not _is_time_feature(c)]
    )
    mw_o3, mw_no2, mw_no = (
        (_MOLAR_MASS["O3"], _MOLAR_MASS["NO2"], _MOLAR_MASS["NO"])
        if unit == "ug_m3"
        else (1.0, 1.0, 1.0)
    )
    o3_obs = np.maximum(pd.to_numeric(work[o3_col], errors="coerce").to_numpy(dtype=float), 0.0)
    no2_obs = np.maximum(pd.to_numeric(work[no2_col], errors="coerce").to_numpy(dtype=float), 0.0)
    o3_mol, no2_mol = o3_obs / mw_o3, no2_obs / mw_no2
    ox_mol = o3_mol + no2_mol
    if has_no:
        assert no_col is not None
        no_obs = np.maximum(pd.to_numeric(work[no_col], errors="coerce").to_numpy(dtype=float), 0.0)
        nox_mol = no2_mol + no_obs / mw_no
    else:
        no_obs = np.zeros_like(o3_obs)
        nox_mol = no2_mol.copy()

    work_chem = work.assign(_Ox_mol=ox_mol, _NOx_mol=nox_mol)
    dw_kw: dict[str, Any] = {
        "covariates": cov_list,
        "variables_resample": res_list,
        "method": method,
        "backend": backend,
        "model_config": model_config,
        "cutoff_days": cutoff_days,
        "n_splits": n_splits,
        "embargo": embargo,
        "n_samples": n_samples,
        "log_transform": log_transform,
        "use_paired": use_paired,
        "n_cores": n_cores,
        "verbose": verbose,
        "icn_estimator": icn_estimator,
        "icn_design": icn_design,
        "icn_pipeline": icn_pipeline,
    }
    ox_df, ox_dew_s = _deweather_series(work_chem, "_Ox_mol", seed=seed, **dw_kw)
    nox_df, nox_dew_s = _deweather_series(work_chem, "_NOx_mol", seed=seed + 101, **dw_kw)

    common_idx = ox_dew_s.index.intersection(nox_dew_s.index)
    if method == "icn":
        fin_mask = ox_dew_s.reindex(common_idx).notna() & nox_dew_s.reindex(common_idx).notna()
        common_idx = common_idx[fin_mask.to_numpy(dtype=bool)]
        if len(common_idx) == 0:
            raise DataError(
                "ICN produced no finite Ox/NOx estimates; supply a longer series or set min_context."
            )
    ox_dew = np.maximum(ox_dew_s.reindex(common_idx).to_numpy(dtype=float), 0.0)
    nox_dew = np.maximum(nox_dew_s.reindex(common_idx).to_numpy(dtype=float), 0.0)

    if has_no:
        work_part = work_chem.assign(_f_no2=np.clip(no2_mol / np.maximum(ox_mol, 1e-6), 0.0, 1.0))
        # Leighton photostationary partitioning depends on instantaneous chemical totals,
        # meteorology, and diurnal solar zenith proxies (`hour*`), never multi-day calendar
        # counters (`date_unix`, `year`, `day_julian`, `dayofyear`, `month`, `doy_*`).
        part_covs = list(
            dict.fromkeys(
                [
                    *[
                        c
                        for c in cov_list
                        if (not _is_time_feature(c)) or c in ("hour", "hour_sin", "hour_cos")
                    ],
                    "_Ox_mol",
                    "_NOx_mol",
                ]
            )
        )
        df_part = prepare_data(
            work_part,
            target="_f_no2",
            covariates=part_covs,
            dropna=True,
            split_method="ts",
            train_fraction=1.0,
            seed=seed,
            impute="train_median",
        )
        df_part_dew = (
            df_part.set_index("date").reindex(common_idx).assign(_Ox_mol=ox_dew, _NOx_mol=nox_dew)
        )
        df_part_clim = df_part_dew.assign(_NOx_mol=float(np.nanmean(nox_dew)))
        part_res_vars = [c for c in res_list if c in part_covs and c not in ("_Ox_mol", "_NOx_mol")]

        def _eval_frac_with_model(
            frame: pd.DataFrame, mdl: object, pool_df: pd.DataFrame
        ) -> pd.Series:
            if frame.empty:
                return pd.Series(dtype=float)
            out = normalise(
                frame.reset_index(),
                mdl,
                covariates=part_covs,
                variables_resample=part_res_vars,
                resample_df=pool_df,
                n_samples=n_samples,
                sampling="balanced",
                seed=seed + 303,
                n_cores=n_cores,
                verbose=False,
            )
            return out["normalised"].clip(0.0, 1.0)

        f_dew_s = pd.Series(np.nan, index=common_idx, dtype=float)
        f_clim_s = pd.Series(np.nan, index=common_idx, dtype=float)
        if method in ("dml", "crossfit") and len(df_part) >= max(4, 2 * int(n_splits)):
            part_folds = list(
                blocked_time_cv(df_part, n_splits=n_splits, embargo=embargo, date_col="date")
            )
            for k_f, (tr_idx, te_idx) in enumerate(part_folds):
                if len(tr_idx) == 0 or len(te_idx) == 0:
                    continue
                tr_part = df_part.iloc[tr_idx].copy()
                tr_part["set"] = "training"
                mdl_k = train_model(
                    df=tr_part,
                    target="value",
                    backend=backend,
                    covariates=part_covs,
                    model_config=model_config,
                    seed=seed + 202 + k_f,
                    n_cores=n_cores,
                    verbose=False,
                )
                te_dates = pd.DatetimeIndex(df_part.iloc[te_idx]["date"]).intersection(
                    pd.DatetimeIndex(common_idx)
                )
                if len(te_dates) == 0:
                    continue
                s_d = _eval_frac_with_model(df_part_dew.loc[te_dates], mdl_k, df_part)
                s_c = _eval_frac_with_model(df_part_clim.loc[te_dates], mdl_k, df_part)
                f_dew_s.loc[s_d.index] = s_d.to_numpy(dtype=float)
                f_clim_s.loc[s_c.index] = s_c.to_numpy(dtype=float)

        if f_dew_s.isna().any() or f_clim_s.isna().any():
            part_model = train_model(
                df=df_part,
                target="value",
                backend=backend,
                covariates=part_covs,
                model_config=model_config,
                seed=seed + 202,
                n_cores=n_cores,
                verbose=False,
            )
            rem_idx = common_idx[f_dew_s.isna().to_numpy(dtype=bool)]
            if len(rem_idx) > 0:
                s_d = _eval_frac_with_model(df_part_dew.loc[rem_idx], part_model, df_part)
                s_c = _eval_frac_with_model(df_part_clim.loc[rem_idx], part_model, df_part)
                f_dew_s.loc[s_d.index] = s_d.to_numpy(dtype=float)
                f_clim_s.loc[s_c.index] = s_c.to_numpy(dtype=float)

        f_dew = np.clip(f_dew_s.to_numpy(dtype=float), 0.0, 1.0)
        f_clim = np.clip(f_clim_s.to_numpy(dtype=float), 0.0, 1.0)
        no2_mol_dew = np.clip(f_dew * ox_dew, 0.0, np.minimum(ox_dew, nox_dew))
        no2_clim = np.minimum(f_clim * ox_dew, np.minimum(ox_dew, np.nanmean(nox_dew)))
        titration_series = pd.Series(
            (no2_clim - no2_mol_dew) * mw_o3, index=common_idx, name="O3_titration_effect"
        )
    else:
        # Without observed NO, total NOx is unobserved (`nox_dew` is standalone deweathered NO2).
        # Projecting standalone NO2 onto [0, ox_dew] enforces exact Ox = O3 + NO2 closure
        # without fitting a degenerate y/x ratio model or taking min(est_1, est_2).
        no2_mol_dew = np.clip(nox_dew, 0.0, ox_dew)
        f_dew = np.where(
            ox_dew > 1e-12, np.clip(no2_mol_dew / np.maximum(ox_dew, 1e-12), 0.0, 1.0), 0.0
        )
        titration_series = pd.Series(0.0, index=common_idx, name="O3_titration_effect")

    o3_mass_dew = np.maximum(0.0, ox_dew - no2_mol_dew) * mw_o3
    no2_mass_dew = no2_mol_dew * mw_no2
    no_mass_dew = (
        np.maximum(0.0, nox_dew - no2_mol_dew) * mw_no if has_no else np.zeros_like(ox_dew)
    )

    obs_frame = (
        pd.DataFrame(
            {
                "date": work["date"].to_numpy(),
                "O3_observed": o3_obs,
                "NO2_observed": no2_obs,
                "NO_observed": no_obs,
            }
        )
        .groupby("date", as_index=True)
        .mean()
        .reindex(common_idx)
    )
    o3_obs_g = obs_frame["O3_observed"].to_numpy(dtype=float)
    no2_obs_g = obs_frame["NO2_observed"].to_numpy(dtype=float)
    no_obs_g = obs_frame["NO_observed"].to_numpy(dtype=float)

    species_dict: dict[str, Any] = {
        "O3_observed": o3_obs_g,
        "O3_normalised": o3_mass_dew,
        "NO2_observed": no2_obs_g,
        "NO2_normalised": no2_mass_dew,
        "Ox_observed": o3_obs_g + no2_obs_g,
        "Ox_normalised": o3_mass_dew + no2_mass_dew,
        "NOx_observed": no2_obs_g + no_obs_g if has_no else no2_obs_g,
        "NOx_normalised": no2_mass_dew + no_mass_dew if has_no else no2_mass_dew,
        "O3_titration_effect": titration_series.to_numpy(dtype=float),
        "f_no2_normalised": np.divide(
            no2_mol_dew, ox_dew, out=np.zeros_like(ox_dew), where=ox_dew > 0
        ),
    }
    if has_no:
        species_dict["f_no2_unprojected"] = f_dew
        species_dict["NO_observed"], species_dict["NO_normalised"] = no_obs_g, no_mass_dew
        if unit == "ug_m3":
            # The regulatory NOx: the molar total in NO2's mass (UK AURN, EEA "NOx as NO2").
            species_dict["NOx_as_NO2_observed"] = no2_obs_g + no_obs_g * (mw_no2 / mw_no)
            species_dict["NOx_as_NO2_normalised"] = nox_dew * mw_no2

    species_df = pd.DataFrame(species_dict, index=pd.Index(common_idx, name="date"))
    micro_to_mol = 1e-6 if unit == "ug_m3" else 1.0
    cons_err = ox_conservation_error(
        species_df,
        unit=unit,
        ox_mol=ox_dew * micro_to_mol,
        nox_mol=nox_dew * micro_to_mol if has_no else None,
    )
    return ConservedOxResult(
        species=species_df,
        ox_result=ox_df,
        nox_result=nox_df,
        titration_reallocation=titration_series,
        unit=unit,
        method=method,
        conservation_max_err=cons_err,
    )


def _inject_precursors(
    frame: pd.DataFrame, prec_df: pd.DataFrame, prec_list: Sequence[str]
) -> pd.DataFrame:
    out = frame.copy()
    dates = pd.DatetimeIndex(out["date"])
    for p_col in prec_list:
        if p_col in out.columns and p_col in prec_df.columns:
            mapped = prec_df[p_col].reindex(dates).to_numpy(dtype=float)
            if not np.isfinite(mapped).all():
                raise DataError(f"Missing normalised precursor estimates for {p_col!r}.")
            out[p_col] = mapped
    return out


def _deweather_structural_g(
    df_fact: pd.DataFrame,
    target_col: str,
    *,
    prec_df: pd.DataFrame,
    prec_list: list[str],
    sec_covs: list[str],
    met_res: list[str],
    method: str,
    backend: str,
    model_config: dict[str, Any] | None,
    cutoff_days: float,
    n_splits: int,
    embargo: int,
    n_samples: int,
    log_transform: bool,
    use_paired: bool,
    seed: int,
    n_cores: int | None,
    verbose: bool,
) -> tuple[pd.DataFrame, pd.Series]:
    """Fit structural response g(P_obs, W_obs, tau) on factual data, then evaluate
    the mediation G-formula E_W[g(P_dew, W, tau)] while preserving factual residuals.
    """
    n_cores_eff = resolve_workers(n_cores)
    paired_mode = "log_ratio" if log_transform else "additive"

    if method == "standard":
        df_prep, mdl = build_model(
            df_fact,
            target=target_col,
            backend=backend,
            covariates=sec_covs,
            model_config=model_config,
            seed=seed,
            n_cores=n_cores,
            verbose=verbose,
            log_transform=bool(log_transform),
        )
        df_eval = _inject_precursors(df_prep, prec_df, prec_list)
        cond_df = normalise(
            df_eval,
            mdl,
            covariates=sec_covs,
            variables_resample=met_res,
            resample_df=df_prep,
            n_samples=n_samples,
            paired=False,
            sampling="balanced",
            seed=seed,
            n_cores=n_cores,
            verbose=verbose,
            log_transform=bool(log_transform),
        )
        raw_fact = np.asarray(ml_predict(mdl, df_prep, num_threads=n_cores_eff), dtype=float)
        y_fact_row = _back_transform_values(raw_fact) if log_transform else raw_fact
        fact_al = (
            pd.Series(y_fact_row, index=pd.Index(df_prep["date"].to_numpy(), name="date"))
            .groupby(level=0)
            .mean()
            .reindex(cond_df.index)
            .to_numpy(dtype=float)
        )
        norm_al = cond_df["normalised"].to_numpy(dtype=float)
        obs_al = cond_df["observed"].to_numpy(dtype=float)
        cond_df["factual"] = fact_al
        cond_df["weather_effect"] = fact_al - norm_al
        cond_df["paired"] = _compute_paired_series(
            obs_al, fact_al, norm_al, mode=paired_mode, floor=1e-6
        )
    elif method == "crossfit":
        df_base, _ = _prepare_cv_base(df_fact, target_col, sec_covs, sec_covs, None, seed)
        folds = list(blocked_time_cv(df_base, n_splits=n_splits, embargo=embargo, date_col="date"))
        fold_frames: list[pd.DataFrame] = []
        for k_f, (tr_idx, te_idx) in enumerate(folds):
            df_tr, df_te, pool_k = _prepare_cv_fold(
                df_base,
                tr_idx,
                te_idx,
                impute="train_median",
                max_gap=6,
                circular_cols=None,
                ext_pool=None,
                log_transform=bool(log_transform),
            )
            mdl_k = train_model(
                df=df_tr,
                target="value",
                backend=backend,
                covariates=sec_covs,
                model_config=model_config,
                seed=int(seed) + k_f,
                verbose=bool(verbose and k_f == 0),
                n_cores=n_cores,
            )
            df_te_eval = _inject_precursors(df_te, prec_df, prec_list)
            norm_k = normalise(
                df_te_eval,
                mdl_k,
                covariates=sec_covs,
                variables_resample=met_res,
                resample_df=pool_k,
                n_samples=n_samples,
                paired=False,
                sampling="balanced",
                seed=int(seed),
                n_cores=n_cores,
                log_transform=bool(log_transform),
                verbose=False,
            )
            raw_fact_k = np.asarray(ml_predict(mdl_k, df_te, num_threads=n_cores_eff), dtype=float)
            y_fact_k = _back_transform_values(raw_fact_k) if log_transform else raw_fact_k
            fact_al_k = (
                pd.Series(y_fact_k, index=pd.Index(df_te["date"].to_numpy(), name="date"))
                .groupby(level=0)
                .mean()
                .reindex(norm_k.index)
                .to_numpy(dtype=float)
            )
            norm_al_k = norm_k["normalised"].to_numpy(dtype=float)
            obs_al_k = norm_k["observed"].to_numpy(dtype=float)
            norm_k["factual"] = fact_al_k
            norm_k["weather_effect"] = fact_al_k - norm_al_k
            norm_k["paired"] = _compute_paired_series(
                obs_al_k, fact_al_k, norm_al_k, mode=paired_mode, floor=1e-6
            )
            norm_k["fold"] = int(k_f)
            fold_frames.append(norm_k)
        cond_df = pd.concat(fold_frames, axis=0).sort_index()
        cond_df.index.name = "date"
    else:
        # method == "dml": fit factual partially-linear Robinson DML model y = m(t) + g(P_obs, W_obs, tau),
        # then shift g's weather-marginal expectation from P_obs to P_dew on each held-out fold.
        dml_fact = dml_normalise(
            df_fact,
            target=target_col,
            covariates=sec_covs,
            variables_resample=met_res,
            backend=backend,
            model_config=model_config,
            cutoff_days=cutoff_days,
            n_splits=n_splits,
            embargo=embargo,
            paired=paired_mode,
            n_samples=n_samples,
            log_transform=bool(log_transform),
            sampling="balanced",
            seed=seed,
            n_cores=n_cores,
            compute_oof_metrics=False,
            verbose=verbose,
        )
        cond_df = dml_fact.normalised.copy()
        tree_covs = [str(c) for c in extract_features(dml_fact.fold_models[0])]
        tree_res = [c for c in met_res if c in tree_covs]
        df_base, _ = _prepare_cv_base(df_fact, target_col, sec_covs, tree_covs, None, seed)
        folds = list(blocked_time_cv(df_base, n_splits=n_splits, embargo=embargo, date_col="date"))
        g_obs_parts: list[pd.Series] = []
        g_cond_parts: list[pd.Series] = []
        for k_f, (tr_idx, te_idx) in enumerate(folds):
            _, df_te, pool_k = _prepare_cv_fold(
                df_base,
                tr_idx,
                te_idx,
                impute="train_median",
                max_gap=6,
                circular_cols=None,
                ext_pool=None,
                log_transform=bool(log_transform),
            )
            mdl_k = dml_fact.fold_models[k_f]
            df_te_obs = df_te.assign(value=0.0)
            df_te_cond = _inject_precursors(df_te_obs, prec_df, prec_list)
            go = normalise(
                df_te_obs,
                mdl_k,
                covariates=tree_covs,
                variables_resample=tree_res,
                resample_df=pool_k,
                n_samples=n_samples,
                paired=False,
                sampling="balanced",
                seed=int(seed),
                n_cores=n_cores,
                log_transform=bool(log_transform),
                verbose=False,
            )["normalised"]
            gc = normalise(
                df_te_cond,
                mdl_k,
                covariates=tree_covs,
                variables_resample=tree_res,
                resample_df=pool_k,
                n_samples=n_samples,
                paired=False,
                sampling="balanced",
                seed=int(seed),
                n_cores=n_cores,
                log_transform=bool(log_transform),
                verbose=False,
            )["normalised"]
            g_obs_parts.append(go)
            g_cond_parts.append(gc)
        g_obs_all = (
            pd.concat(g_obs_parts, axis=0).sort_index().reindex(cond_df.index).to_numpy(float)
        )
        g_cond_all = (
            pd.concat(g_cond_parts, axis=0).sort_index().reindex(cond_df.index).to_numpy(float)
        )
        base_norm = cond_df["normalised"].to_numpy(dtype=float)
        if log_transform:
            cond_norm = _geom_back(
                np.log1p(np.maximum(base_norm, 0.0))
                + np.log1p(np.maximum(g_cond_all, 0.0))
                - np.log1p(np.maximum(g_obs_all, 0.0))
            )
        else:
            cond_norm = base_norm + (g_cond_all - g_obs_all)
        obs_al = cond_df["observed"].to_numpy(dtype=float)
        fact_al = cond_df["factual"].to_numpy(dtype=float)
        cond_df["normalised"] = cond_norm
        cond_df["weather_effect"] = fact_al - cond_norm
        cond_df["paired"] = _compute_paired_series(
            obs_al, fact_al, cond_norm, mode=paired_mode, floor=1e-6
        )

    col = "paired" if (use_paired and "paired" in cond_df.columns) else "normalised"
    return cond_df, cond_df[col].astype(float)


def normalise_regime_conditioned(
    df: pd.DataFrame,
    target: str,
    precursors: Sequence[str],
    *,
    covariates: Sequence[str],
    variables_resample: Sequence[str] | None = None,
    method: str = "dml",
    backend: str = "lightgbm",
    model_config: dict[str, Any] | None = None,
    cutoff_days: float = 30.0,
    n_splits: int = 5,
    embargo: int = _CROSSFIT_DEFAULT_EMBARGO,
    n_samples: int = 300,
    log_transform: bool = False,
    use_paired: bool = False,
    seed: int = DEFAULT_SEED,
    n_cores: int | None = None,
    verbose: bool = False,
) -> RegimeConditionedResult:
    """Deweather a secondary pollutant conditioned on deweathered primary precursors.

    By default compare integrated predictions at normalised precursors.
    use_paired=True selects residual-paired precursors and paired contrasts.
    Both contrast columns use the selected precursor inputs.
    """
    if method not in ("dml", "crossfit", "standard"):
        raise ConfigError(f"`method` must be 'dml', 'crossfit', or 'standard', got {method!r}.")
    prec_list = list(dict.fromkeys(str(p) for p in precursors))
    if not prec_list:
        raise ConfigError("`precursors` must contain at least one column name.")
    if not covariates:
        raise ConfigError("`covariates` must be non-empty.")

    work = process_date(df.copy()) if "date" not in df.columns else df.copy()
    if "date" not in work.columns or target not in work.columns:
        raise DataError(f"`df` must contain 'date' and target column {target!r}.")
    missing_p = [p for p in prec_list if p not in work.columns]
    if missing_p:
        raise DataError(f"Precursor column(s) absent from `df`: {missing_p}")

    cov_list = [str(c) for c in covariates]
    prec_covs = [c for c in cov_list if c not in prec_list]
    if not prec_covs:
        raise ConfigError("`covariates` must contain predictors outside `precursors`.")
    met_res = (
        [str(c) for c in variables_resample if c not in prec_list]
        if variables_resample is not None
        else [c for c in prec_covs if not _is_time_feature(c)]
    )

    dw_kw: dict[str, Any] = {
        "variables_resample": met_res,
        "method": method,
        "backend": backend,
        "model_config": model_config,
        "cutoff_days": cutoff_days,
        "n_splits": n_splits,
        "embargo": embargo,
        "n_samples": n_samples,
        "log_transform": log_transform,
        "use_paired": use_paired,
        "n_cores": n_cores,
        "verbose": verbose,
    }
    prec_series = {
        p_col: _deweather_series(
            work, p_col, covariates=prec_covs, seed=seed + 17 * (idx_p + 1), **dw_kw
        )[1]
        for idx_p, p_col in enumerate(prec_list)
    }
    prec_df = pd.DataFrame(prec_series)
    prec_df.index.name = "date"

    sec_covs = list(dict.fromkeys([*cov_list, *prec_list]))
    cond_df, cond_s = _deweather_structural_g(
        work,
        target,
        prec_df=prec_df,
        prec_list=prec_list,
        sec_covs=sec_covs,
        met_res=met_res,
        seed=seed + 500,
        method=method,
        backend=backend,
        model_config=model_config,
        cutoff_days=cutoff_days,
        n_splits=n_splits,
        embargo=embargo,
        n_samples=n_samples,
        log_transform=log_transform,
        use_paired=use_paired,
        n_cores=n_cores,
        verbose=verbose,
    )
    uncond_df, uncond_s = _deweather_series(
        work, target, covariates=prec_covs, seed=seed + 600, **dw_kw
    )

    common = cond_df.index.intersection(uncond_s.index)
    regime_eff = (cond_s.reindex(common) - uncond_s.reindex(common)).rename(
        "precursor_regime_effect"
    )
    out_df = cond_df.loc[common].copy()
    out_df["normalised_unconditioned"] = uncond_df["normalised"].reindex(common)
    out_df["paired_unconditioned"] = uncond_df["paired"].reindex(common)
    out_df["regime_normalised"] = out_df["normalised"] - out_df["normalised_unconditioned"]
    out_df["regime_paired"] = out_df["paired"] - out_df["paired_unconditioned"]
    out_df["precursor_regime_effect"] = regime_eff.to_numpy(dtype=float)

    return RegimeConditionedResult(
        normalised=out_df,
        precursors=prec_df.reindex(common),
        precursor_regime_effect=regime_eff,
        method=method,
        target=target,
        precursor_names=prec_list,
    )
