"""Counterfactual adapters for separable and sparse-shock world models."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import fields
from logging import Logger
from typing import Any

import numpy as np
import pandas as pd

from ..core.attribution import _met_result
from ..core.engine import CounterfactualResult, EngineCapabilities, EngineFit, check_options
from ..core.exceptions import ConfigError
from ..core.met_coords import _check_world_model_selection, _is_time_feature, _world_model_met_cols
from ._common import (
    _build_calendar_basis,
    _build_met_design,
    _extract_unit_frame,
    _ridge_cv_fit,
    _standardize_apply,
)
from .latent_wm import SeparableWorldModel, WorldModelConfig, fit_world_model
from .shock_ssm import ShockSSMConfig, ShockSSMWorldModel


class WorldModelEngine:
    name = "world_model"

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            supports_exact_integration=True,
            supports_paired=True,
            supports_quantiles=True,
            supports_multivariate=True,
        )

    def fit(
        self,
        df: pd.DataFrame,
        target: str | Sequence[str],
        *,
        covariates: Sequence[str],
        **options: Any,
    ) -> EngineFit:
        check_options(self.name, options, ("model_config", "seed", "variables_resample"))
        settings = dict(options.get("model_config") or {})
        if unknown := sorted(set(settings) - {f.name for f in fields(WorldModelConfig)}):
            raise ConfigError(f"`model_config` has no world-model setting named {unknown}.")
        if "seed" in options:
            settings.setdefault("seed", options["seed"])
        targets = [target] if isinstance(target, str) else list(target)
        if not targets or len(set(targets)) != len(targets):
            raise ConfigError("The world model requires distinct target columns.")
        met = _world_model_met_cols(df, covariates, options.get("variables_resample"))
        if set(met).intersection(targets):
            raise ConfigError("A target cannot be a meteorological predictor.")
        model = fit_world_model(df, targets, met, config=WorldModelConfig(**settings))
        return EngineFit(df, model, tuple(targets))

    def intervene(self, fit: EngineFit, **options: Any) -> CounterfactualResult:
        model: SeparableWorldModel = fit.model
        selection = options.pop("variables_resample", None)
        for common, native in (("resample_df", "pool_df"), ("return_quantiles", "quantiles")):
            if common in options:
                if native in options:
                    raise ConfigError(f"Specify only one of {common}, {native}.")
                options[native] = options.pop(common)
        check_options(
            self.name,
            options,
            ("n_samples", "paired", "pool_df", "quantiles", "seed", "method", "n_quad"),
        )
        if not isinstance(options.get("paired", True), bool):
            raise ConfigError("Only boolean latent pairing is supported.")
        if options.get("method", "auto") not in ("auto", "mc", "exact"):
            raise ConfigError("World-model method must be auto, mc or exact.")
        if "n_quad" in options and options.get("method") == "mc":
            raise ConfigError("n_quad applies only to deterministic integration.")
        _check_world_model_selection(selection, model._met_cols)
        result = model.normalise(fit.df, **options)
        return CounterfactualResult(
            result.to_normet_frame(),
            tuple(result.species),
            separability_audit={
                "latent": result.latent_audit,
                "raw": result.raw_audit,
                "gain": result.separability_gain,
            },
            metadata=result.metadata,
        )

    @staticmethod
    def sample_draws(fit: EngineFit, **options: Any) -> Any:
        _check_world_model_selection(options.pop("variables_resample", None), fit.model._met_cols)
        return fit.model.sample_normalised_draws(fit.df, **options)

    @staticmethod
    def remove_weather(
        pre: pd.DataFrame,
        unit: str,
        date_col: str,
        unit_col: str,
        outcome_col: str,
        met: list[str],
        min_rows: int,
    ) -> pd.Series:
        """Subtract one unit's fitted weather response from its pre-cutoff outcome.

        A ridge regression on a calendar basis and a spline basis of ``met`` is fitted
        to this unit alone, and only the weather part is removed. The calendar part
        stays in: it carries the emission cycle that donors should share. Rows missing
        the outcome or any weather column come back as NaN.
        """
        sub = _extract_unit_frame(pre, unit_col, unit, date_col)
        num = sub[[outcome_col, *met]].apply(pd.to_numeric, errors="coerce").astype(float)
        out = pd.Series(np.nan, index=sub.index, name=unit, dtype=float)
        ok = np.isfinite(num.to_numpy()).all(axis=1)
        if int(ok.sum()) < min_rows:
            return out
        num = num.loc[ok]
        y = num[outcome_col].to_numpy(dtype=float)
        cal = _build_calendar_basis(pd.DatetimeIndex(num.index), n_harmonics=2)
        weather, _ = _build_met_design(num, met, met_head="gam", degree=1, n_knots=6)
        x = np.hstack([cal, weather])
        coef, _, mu, sd, _ = _ridge_cv_fit(x, y, alphas=(0.1, 1.0, 10.0, 50.0))
        k = cal.shape[1]
        out.loc[ok] = y - _standardize_apply(x, mu, sd)[:, k:] @ coef[k:, 0]
        return out

    def decompose(
        self,
        fit: EngineFit,
        *,
        method: str,
        require_terms: bool,
        attribute: Callable[
            [list[str], Callable[[list[str]], np.ndarray]], tuple[np.ndarray, dict[str, np.ndarray]]
        ],
        log: Logger,
        include_diagnostics: bool,
    ) -> pd.DataFrame:
        """Integrate latent terms with the caller's requested attribution rule."""
        df_s, wm = fit.df, fit.model
        if len(wm._species) != 1:
            raise ConfigError(
                f"`decompose` needs a world model of one species; this one has {wm._species}."
            )

        paired = self.intervene(fit, paired=True, method="exact")
        result = pd.DataFrame({"observed": paired.df["observed"].to_numpy(float)}, index=df_s.index)
        emi_total = paired.df["paired"].to_numpy(dtype=float)
        X_met, X_met_raw = wm._build_met_features(df_s, fit_state=False)
        base, met = wm._predict_latent_components(
            wm._calendar_basis(pd.DatetimeIndex(df_s.index)), X_met, X_met_raw
        )
        # Hours with missing met carry no weather effect: out of the pools, NaN in the split.
        no_met = ~wm._met_observed(df_s)
        met[no_met] = np.nan
        # Under a seasonal met response the record's weather is integrated at each
        # row's own phase, so the pools below become functions of the phase.
        season = bool(getattr(wm, "_season_on", False))
        phase = wm._frame_phase(df_s) if season else None
        if season:
            met_parts = wm._met_effect_parts(
                wm._build_met_features(df_s, fit_state=False, base_only=True)[0]
            )
            for part in met_parts:
                part[no_met] = np.nan

        def _pool(
            fixed: np.ndarray, parts: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        ) -> Any:
            """The pool ``met + fixed``, or its phase-dependent form under a seasonal response."""
            if not season:
                return met + fixed if parts is None else fixed
            use = met_parts if parts is None else parts
            return lambda tau, f=fixed, u=use: wm._at_phase(u, tau) + f

        if method == "emission":
            calendar_only = paired.df["normalised"].to_numpy(dtype=float)
            terms = wm._calendar_terms(df_s)
            span_days = float((wm._cal_basis or {}).get("span_days", np.inf))
            if "day_julian" in terms and span_days < 360.0:
                log.warning(
                    "The model was fitted on %.0f days: below a year its trend (date_unix) and annual cycle (day_julian) cannot be told apart, so read their sum.",
                    span_days,
                )
            names = list(terms)
            free = sum((terms[n] for n in names), np.zeros_like(met))
            emi_base = float(np.nanmean(wm._quadrature_mean(base - free, _pool(free), phase=phase)))
            previous: float | np.ndarray = emi_base
            for i, name in enumerate(names):
                free = sum((terms[n] for n in names[i + 1 :]), np.zeros_like(met))
                current = (
                    calendar_only
                    if i == len(names) - 1
                    else wm._quadrature_mean(base - free, _pool(free), phase=phase)
                )
                result[name], previous = current - previous, current
            result["emi_total"], result["emi_noise"], result["emi_base"] = (
                emi_total,
                emi_total - calendar_only,
                emi_base,
            )
        else:
            met_terms = wm._met_terms(df_s)
            term_parts = wm._met_term_parts(df_s) if season else None
            if met_terms is None:
                if require_terms:
                    raise ConfigError(
                        "This world model's meteorological term is not a sum over single variables, so it cannot be attributed to them."
                    )
                log.warning(
                    "This world model's meteorological term is not a sum over single variables; only the weather's total is reported."
                )
                met_terms = {}
            for part in (
                *met_terms.values(),
                *(a for ps in (term_parts or {}).values() for a in ps),
            ):
                part[no_met] = np.nan
            contributions: dict[str, np.ndarray] = {}
            if met_terms:
                ranked = sorted(met_terms, key=lambda c: -float(np.nanstd(met_terms[c])))
                observed = paired.df[["observed"]].to_numpy(dtype=float)
                latent = np.full_like(base, np.nan)
                finite = np.isfinite(observed[:, 0])
                latent[finite] = wm.encode(observed[finite])
                anchor = base + (latent - (base + met))
                carried = np.where(
                    finite, np.nan_to_num(wm.shortfall(observed)[:, 0], nan=0.0), np.nan
                )
                clamp_nonneg = wm._has_bg() or bool(getattr(wm, "_nonneg_targets", True))

                def _with_shortfall(q_mean: np.ndarray) -> np.ndarray:
                    vals = q_mean + carried
                    if clamp_nonneg:
                        vals = np.where(np.isnan(vals), np.nan, np.maximum(0.0, vals))
                    return vals

                def value_of(resample: list[str]) -> np.ndarray:
                    if len(resample) == len(met_terms):
                        return emi_total
                    pool = sum((met_terms[c] for c in resample), np.zeros_like(met))
                    if not season or term_parts is None:
                        return _with_shortfall(wm._quadrature_mean(anchor + (met - pool), pool))
                    pa, pb, pc = (
                        np.sum([term_parts[c][k] for c in resample], axis=0) for k in range(3)
                    )
                    return _with_shortfall(
                        wm._quadrature_mean(
                            anchor + (met - pool),
                            _pool(np.zeros_like(met), (pa, pb, pc)),
                            phase=phase,
                        )
                    )

                emi_total, contributions = attribute(ranked, value_of)
            result = _met_result(
                result, emi_total, contributions, include_diagnostics=include_diagnostics
            )

        result.attrs["method"] = "world_model_exact"
        result.attrs["separability_gain"] = (paired.separability_audit or {})["gain"]
        return result


class ShockSSMEngine:
    """One fixed reference pool, integrated jointly over the weather columns."""

    name = "shock_ssm"

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            supports_exact_integration=True, supports_paired=True, supports_sparse_shocks=True
        )

    @staticmethod
    def _selection(selection: Sequence[str] | None, weather: Sequence[str]) -> None:
        if selection is not None and (
            not isinstance(selection, Sequence)
            or isinstance(selection, str)
            or not all(isinstance(c, str) for c in selection)
            or len(selection) != len(weather)
            or set(selection) != set(weather)
        ):
            raise ConfigError("shock_ssm requires all weather variables_resample together.")

    def fit(
        self,
        df: pd.DataFrame,
        target: str | Sequence[str],
        *,
        covariates: Sequence[str],
        **options: Any,
    ) -> EngineFit:
        check_options(self.name, options, ("model_config", "config", "seed", "variables_resample"))
        if not isinstance(target, str):
            raise ConfigError("shock_ssm requires a single target.")
        if "config" in options:
            if "model_config" in options or "seed" in options:
                raise ConfigError("Pass config alone or use model_config and seed.")
            config = options["config"]
            if not isinstance(config, ShockSSMConfig):
                raise ConfigError("Expected a ShockSSMConfig.")
        else:
            settings = options.get("model_config")
            if settings is not None and (
                not isinstance(settings, Mapping) or not all(isinstance(k, str) for k in settings)
            ):
                raise ConfigError("model_config must be a mapping.")
            params = dict(settings or {})
            check_options(self.name, params, ShockSSMConfig)
            if "seed" in options:
                if "seed" in params:
                    raise ConfigError("Duplicate seed in model_config and fit.")
                params["seed"] = options["seed"]
            config = ShockSSMConfig(**params)
        if not isinstance(covariates, Sequence) or isinstance(covariates, str):
            raise ConfigError("Expected a sequence of predictor names.")
        weather = tuple(c for c in covariates if not _is_time_feature(c))
        self._selection(options.get("variables_resample"), weather)
        model = ShockSSMWorldModel(config).fit(df, target, covariates)
        return EngineFit(df, model, (target,))

    def intervene(self, fit: EngineFit, **options: Any) -> CounterfactualResult:
        check_options(
            self.name, options, ("method", "paired", "variables_resample", "resample_df", "pool_df")
        )
        if options.pop("method", "auto") not in ("exact", "auto"):
            raise ConfigError("shock_ssm supports only exact integration.")
        if "resample_df" in options:
            if "pool_df" in options:
                raise ConfigError("Specify only one of resample_df and pool_df.")
            options["pool_df"] = options.pop("resample_df")
        model = fit.model
        if not isinstance(model, ShockSSMWorldModel) or model._fit is None:
            raise ConfigError("Expected a fitted ShockSSMWorldModel.")
        if fit.species != (model._fit.target,):
            raise ConfigError("EngineFit species must match the trained target.")
        self._selection(options.pop("variables_resample", None), model._fit.met)
        result = model.normalise(fit.df, **options)
        return CounterfactualResult(
            result.df,
            fit.species,
            metadata={**result.metadata, "events": result.events, "states": result.states},
        )
