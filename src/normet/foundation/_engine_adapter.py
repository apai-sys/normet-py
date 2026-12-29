"""Zero-shot adapter using the public in-context façade and Chronos run specifications."""

from __future__ import annotations

from collections.abc import Sequence
from logging import Logger
from typing import Any

import numpy as np
import pandas as pd

from ..core.engine import CounterfactualResult, EngineCapabilities, EngineFit, check_options
from ..core.exceptions import ConfigError
from .estimator import CHRONOS_DEFAULT_SAMPLES, ChronosEstimator, to_indexed_frame
from .in_context import (
    ICNDesign,
    ICNResult,
    normalise_in_context,
    normalise_in_context_multivariate,
)
from .operators import (
    chronos_pdp,
    chronos_scm,
    select_donors_by_embedding,
)
from .run_spec import resolve_chronos_run_spec
from .runner import ChronosRunner


def _frame(result: ICNResult, paired: bool) -> pd.DataFrame:
    frame = result.to_normet_frame(include_factual=True)
    if not paired:
        frame = frame.drop(
            columns=[c for c in frame if c == "paired" or str(c).startswith("paired_")]
        )
    return frame


def _result(result: ICNResult, target: str, paired: bool) -> CounterfactualResult:
    return CounterfactualResult(
        _frame(result, paired),
        (target,),
        support_audit=result.diagnostics.get("support"),
        metadata=result.diagnostics,
    )


class ChronosICNEngine:
    """Direct ICN inference and optional operations on a shared Chronos checkpoint."""

    name = "icn"
    default_samples = CHRONOS_DEFAULT_SAMPLES

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            supports_quantiles=True,
            supports_paired=True,
            supports_multivariate=True,
            supports_multisite=True,
        )

    def fit(
        self,
        df: pd.DataFrame,
        target: str | Sequence[str],
        *,
        covariates: Sequence[str],
        **options: Any,
    ) -> EngineFit:
        check_options(
            self.name, options, ("estimator", "design", "pipeline", "seed", "log_transform")
        )
        targets = (target,) if isinstance(target, str) else tuple(target)
        if not targets or len(set(targets)) != len(targets):
            raise ConfigError("ICN requires distinct target columns.")
        estimator = options.get("estimator")
        past = getattr(estimator, "past_only_covariates", None) or ()
        required = [*targets, *covariates, *past]
        if missing := [c for c in required if c not in df]:
            raise ConfigError(f"Missing ICN columns: {missing}.")
        if set(targets).intersection((*covariates, *past)):
            raise ConfigError("An ICN target cannot be a covariate.")
        keep = list(dict.fromkeys(c for c in ("date", *required) if c in df))
        indexed = to_indexed_frame(df[keep])
        if estimator is None:
            estimator = ChronosEstimator(met_covariates=covariates)
        design = options.get("design")
        if design is None:
            min_ctx = (
                min(336, max(48, len(indexed) // 4))
                if len(indexed) <= int(getattr(estimator, "context_length", 2048)) + 336
                else None
            )
            design = ICNDesign.v1(
                log_transform=bool(options.get("log_transform")),
                seed=options.get("seed", 0),
                min_context=min_ctx,
            )
        elif "seed" in options or "log_transform" in options:
            raise ConfigError("Specify seed and log_transform in the explicit ICN design.")
        return EngineFit(
            indexed, estimator, targets, {"design": design, "pipeline": options.get("pipeline")}
        )

    def intervene(self, fit: EngineFit, **options: Any) -> CounterfactualResult:
        check_options(
            self.name,
            options,
            (
                "variables_resample",
                "resample_df",
                "return_quantiles",
                "past_only_covariates",
                "paired",
            ),
        )
        paired = options.get("paired", True)
        if not isinstance(paired, bool):
            raise ConfigError("Set paired_mode in the ICN design and use a boolean paired flag.")
        for name in ("variables_resample", "past_only_covariates"):
            requested = options.get(name)
            if requested is not None and (
                invalid := sorted(
                    set(requested) - set(fit.df) | (set(requested) & set(fit.species))
                )
            ):
                raise ConfigError(f"Invalid {name} for ICN: {invalid}.")
        kwargs = dict(
            fit.options,
            met_features=options.get("variables_resample"),
            schema="normet",
            pool=options.get("resample_df"),
            quantiles=options.get("return_quantiles"),
            past_only_covariates=options.get("past_only_covariates"),
        )
        if len(fit.species) == 1:
            target = fit.species[0]
            return _result(
                normalise_in_context(fit.model, fit.df, target, **kwargs), target, paired
            )
        results = normalise_in_context_multivariate(fit.model, fit.df, fit.species, **kwargs)
        frame = pd.concat(
            [_frame(r, paired).add_prefix(f"{key}_") for key, r in results.items()],
            axis=1,
        )
        return CounterfactualResult(
            frame,
            fit.species,
            support_audit={k: r.diagnostics.get("support") for k, r in results.items()},
            metadata={k: r.diagnostics for k, r in results.items()},
        )

    indexed_frame = staticmethod(to_indexed_frame)
    resolve_spec = staticmethod(resolve_chronos_run_spec)
    open_runner = staticmethod(ChronosRunner.open)
    scm = staticmethod(chronos_scm)
    select_donors = staticmethod(select_donors_by_embedding)

    @staticmethod
    def anomaly_scores(*args: Any, **kwargs: Any) -> pd.DataFrame:
        from . import chronos_anomaly_scores

        return chronos_anomaly_scores(*args, **kwargs)

    @staticmethod
    def detect_events(*args: Any, **kwargs: Any) -> pd.DataFrame:
        from . import detect_chronos_events

        return detect_chronos_events(*args, **kwargs)

    @staticmethod
    def estimator(model_path: str | None = None, **settings: Any) -> ChronosEstimator:
        if model_path is not None:
            return ChronosEstimator.load(model_path, device=settings.get("device"))
        return ChronosEstimator(**settings)

    @staticmethod
    def pdp(
        df: pd.DataFrame, model: ChronosEstimator, *, target: str | None, **options: Any
    ) -> pd.DataFrame:
        work = df if isinstance(df.index, pd.DatetimeIndex) else to_indexed_frame(df)
        target_col = target or model.target_col or ("value" if "value" in work.columns else None)
        if target_col is None or target_col not in work.columns:
            raise ValueError("Cannot infer target column for ChronosEstimator PDP; pass `target=`.")
        return chronos_pdp(model, work, target_col, **options)

    @staticmethod
    def validate_index(estimator: ChronosEstimator, index: pd.Index) -> None:
        estimator._check_index(index)

    @staticmethod
    def rank_by_sensitivity(
        est: ChronosEstimator,
        indexed: pd.DataFrame,
        met: list[str],
        *,
        n_anchors: int,
        seed: int,
        ascending: bool,
        log: Logger,
    ) -> list[str]:
        """Rank at eligible anchors using only each anchor's preceding context."""
        horizon, n_ctx = est.prediction_length, est.context_length
        if len(indexed) <= n_ctx + horizon:
            log.warning(
                "only %d rows: need more than %d to rank features by covariate sensitivity; given covariate order is kept.",
                len(indexed),
                n_ctx + horizon,
            )
            return met
        target = indexed["value"].to_numpy(dtype=float)
        valid_anchors = [
            indexed.index[i]
            for i in range(n_ctx, len(indexed) - horizon + 1)
            if est._context_coverage(target[i - n_ctx : i]) >= est.min_context_coverage
        ]
        if not valid_anchors:
            log.warning(
                "no %d-h context has %.0f%% observed to rank features by sensitivity; given covariate order is kept.",
                n_ctx,
                100 * est.min_context_coverage,
            )
            return met
        k_anc = max(1, int(n_anchors))
        anchors = (
            [valid_anchors[-1]]
            if k_anc == 1 or len(valid_anchors) == 1
            else [
                valid_anchors[int(i)]
                for i in np.linspace(
                    0, len(valid_anchors) - 1, min(k_anc, len(valid_anchors)), dtype=int
                )
            ]
        )
        scores = {
            feat: float(
                np.mean(
                    [
                        float(
                            est.covariate_sensitivity(
                                indexed,
                                "value",
                                anchor=a,
                                horizon=horizon,
                                met_features=[feat],
                                random_state=seed,
                            )["mean_abs_shift"]
                        )
                        for a in anchors
                    ]
                )
            )
            for feat in met
        }
        return sorted(met, key=lambda f: scores[f], reverse=not ascending)
