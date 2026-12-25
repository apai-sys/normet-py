"""Run a resolved Chronos specification.

:func:`~normet.foundation.run_spec.resolve_chronos_run_spec` decides what to run.
:class:`ChronosRunner` runs it, so that ``do_all``, the multi-site pipeline, decomposition, the
command line and the GUI load the model, build the weather pool and call it in the same way.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .estimator import ChronosEstimator, add_calendar_covariates, to_indexed_frame
from .in_context import (
    ICNResult,
    MetPool,
    build_icn_draw_bank,
    debias_icn_residuals,
)
from .run_spec import ChronosRunSpec, chronos_manifest_metadata

__all__ = ["ChronosRunner"]


def _reference_pool(pool_obj: Any, met: Sequence[str]) -> MetPool | None:
    if pool_obj is None or isinstance(pool_obj, MetPool):
        return pool_obj
    frame = pool_obj
    if not isinstance(frame.index, pd.DatetimeIndex) and "date" not in frame.columns:
        from ..utils.prepare import process_date

        frame = process_date(frame.copy())
    return MetPool.from_frame(to_indexed_frame(frame), met)


@dataclass
class ChronosRunner:
    """A resolved specification with the live model and weather pool it runs on."""

    spec: ChronosRunSpec
    estimator: Any
    pipeline: Any = None
    pool: MetPool | None = None

    @classmethod
    def open(cls, spec: ChronosRunSpec, runtime: Mapping[str, Any]) -> ChronosRunner:
        """Take the caller's estimator, or load the one the specification names."""
        met = list(spec.met_features)
        estimator, pipeline = runtime["estimator"], runtime["pipeline"]
        if estimator is None:
            if runtime["model_path"] is not None:
                estimator = ChronosEstimator.load(runtime["model_path"], device=spec.device)
            else:
                estimator = ChronosEstimator(met_covariates=met, **spec.estimator_kwargs)
        if getattr(estimator, "met_covariates", met) is None:
            estimator.met_covariates = met
        if pipeline is None and getattr(estimator, "_pipeline", False) is None:
            estimator._load_pipeline()
        return cls(spec, estimator, pipeline, _reference_pool(runtime["pool_obj"], met))

    @property
    def calendar_added(self) -> bool:
        return self.spec.method == "icn" and bool(self.spec.use_calendar)

    def icn_frame(self, indexed: pd.DataFrame) -> pd.DataFrame:
        """The frame ICN reads: *indexed*, with calendar covariates unless they are off."""
        return add_calendar_covariates(indexed) if self.calendar_added else indexed

    def _met(self, met_features: Sequence[str] | None) -> list[str]:
        """The variables to resample. An empty list resamples none, the base of an attribution."""
        return list(self.spec.met_features if met_features is None else met_features)

    def icn(
        self,
        frame: pd.DataFrame,
        target: str,
        *,
        met_features: Sequence[str] | None = None,
        save_bank: str | Path | None = None,
    ) -> ICNResult:
        """Run ICN on a frame from :meth:`icn_frame`; ``save_bank`` also stores its draws."""
        options: dict[str, Any] = {
            "design": self.spec.design,
            "pipeline": self.pipeline,
            "met_features": self._met(met_features),
            "schema": "normet",
            "pool": self.pool,
            "quantiles": self.spec.quantiles,
            "past_only_covariates": self.spec.past_only_covariates or None,
        }
        if save_bank is None:
            result = self.estimator.normalise_in_context(frame, target, **options)
        else:
            bank = build_icn_draw_bank(self.estimator, frame, target, **options)
            result = bank.aggregate()
            meta = self.metadata(target, diagnostics=result.diagnostics, kind="icn_draw_bank")
            bank.save(Path(save_bank), metadata=meta)
        return self.debias(result, frame)

    def icn_sites(self, frames: Mapping[str, pd.DataFrame], target: str) -> dict[str, ICNResult]:
        """Run ICN jointly over frames from :meth:`icn_frame`. Call :meth:`debias` per site."""
        results: dict[str, ICNResult] = self.estimator.normalise_in_context_multisite(
            frames,
            target,
            design=self.spec.design,
            pipeline=self.pipeline,
            met_features=list(self.spec.met_features),
            schema="normet",
            pool=self.pool,
            quantiles=self.spec.quantiles,
            cross_learning=self.spec.cross_learning,
            past_only_covariates=self.spec.past_only_covariates or None,
        )
        return results

    def debias(self, result: ICNResult, frame: pd.DataFrame) -> ICNResult:
        """Remove the weather left in the residuals if the specification asks for it."""
        if not self.spec.debias:
            return result
        return debias_icn_residuals(
            result,
            frame,
            met_cols=list(self.spec.met_features),
            pool=self.pool,
            seed=self.spec.seed,
        )

    def deweather(
        self,
        indexed: pd.DataFrame,
        target: str,
        *,
        met_features: Sequence[str] | None = None,
        quantiles: Sequence[float] | None = None,
    ) -> pd.DataFrame:
        """Rolling de-weathering, in the ``observed/normalised/qNNN`` layout."""
        out: pd.DataFrame = self.estimator.deweather(
            indexed,
            target,
            met_features=self._met(met_features),
            n_samples=self.spec.n_samples,
            quantiles=tuple(quantiles or self.spec.quantiles or (0.1, 0.5, 0.9)),
            random_state=self.spec.seed,
            schema="normet",
            head=self.spec.head,
            point_estimate=self.spec.point_estimate,
            burn_in=self.spec.burn_in,
            min_context=self.spec.min_context,
        )
        out.index.name = "date"
        return out

    def _provenance(
        self, target: str, diagnostics: Mapping[str, Any] | None, out: pd.DataFrame | None
    ) -> dict[str, Any]:
        stamps = None
        if out is not None:
            valid = out.index[np.isfinite(out["normalised"].to_numpy(dtype=float))]
            stamps = {
                "start": valid[0].isoformat() if len(valid) else None,
                "end": valid[-1].isoformat() if len(valid) else None,
                "n_valid": int(len(valid)),
            }
        return {
            "estimator": self.estimator,
            "target": target,
            "diagnostics": diagnostics,
            "pool_frame": self.pool.df if self.pool is not None else None,
            "calendar_added": self.calendar_added,
            "valid_timestamps": stamps,
        }

    def manifest(
        self,
        target: str,
        *,
        diagnostics: Mapping[str, Any] | None = None,
        out: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """The run's provenance, for ``attrs["chronos_run_spec"]``."""
        return self.spec.to_manifest_dict(**self._provenance(target, diagnostics, out))

    def metadata(
        self,
        target: str,
        *,
        diagnostics: Mapping[str, Any] | None = None,
        out: pd.DataFrame | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        """The full provenance record that is stored beside an output file."""
        return chronos_manifest_metadata(
            self.spec, **self._provenance(target, diagnostics, out), **fields
        )
