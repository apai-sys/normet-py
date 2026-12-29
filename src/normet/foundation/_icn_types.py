"""ICN pipeline protocols, design, results and reusable draw bank."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from ._icn_aggregate import _assemble_icn_result, _merge_dir_results, _mirror_dir_result
from ._icn_records import ICNDesign, ICNResult, _DirResult
from ._icn_serde import (
    _bank_index,
    _design_from_json,
    _design_hash,
    _dir_from_json,
    _dir_to_json,
    _read_bank,
    _restore_float,
    _sanitise_float,
    _write_bank,
)


@runtime_checkable
class ICLPipeline(Protocol):
    """Single-item counterfactual forecaster returning a median trajectory ``(H,)``."""

    def forecast(
        self,
        target_history: np.ndarray,
        past: pd.DataFrame,
        future_met: pd.DataFrame,
        cols: list[str],
        target: str,
    ) -> np.ndarray: ...


@runtime_checkable
class BatchICLPipeline(ICLPipeline, Protocol):
    """Batched extension of :class:`ICLPipeline` for GPU/accelerated passes."""

    def forecast_batch(
        self,
        items: Sequence[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]],
        cols: list[str],
        target: str,
    ) -> np.ndarray: ...


@runtime_checkable
class MultivariateICLPipeline(Protocol):
    """Joint multivariate batched extension for shared-frame multi-target ICN."""

    def forecast_multivariate_batch(
        self,
        items: Sequence[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]],
        cols: list[str],
        targets: Sequence[str],
        quantiles: Sequence[float] | None = None,
    ) -> np.ndarray: ...


@dataclass
class ICNDrawBank:
    """Cached raw ICN draws enabling zero-inference sweeps over aggregation and orientation."""

    index: pd.DatetimeIndex
    observed: np.ndarray
    target: str
    design: ICNDesign
    forward: _DirResult | None
    reverse: _DirResult | None
    quantiles: tuple[float, ...] | None = None
    external_pool: bool = False
    schema: str = "chronos"
    past_only_cols: tuple[str, ...] = ()

    def _merged_dir(self, direction: str | None) -> tuple[str, _DirResult]:
        dir_eff = direction if direction is not None else self.design.direction
        if dir_eff not in ("forward", "reverse", "bidirectional"):
            raise ValueError(f"direction must be forward|reverse|bidirectional, got {dir_eff!r}")
        n = len(self.index)
        if dir_eff == "forward":
            if self.forward is None:
                raise ValueError("ICNDrawBank has no cached 'forward' pass")
            return dir_eff, self.forward
        if dir_eff == "reverse":
            if self.reverse is None:
                raise ValueError("ICNDrawBank has no cached 'reverse' pass")
            return dir_eff, _mirror_dir_result(self.reverse, n)
        if self.forward is None or self.reverse is None:
            raise ValueError("ICNDrawBank requires both forward and reverse passes")
        return dir_eff, _merge_dir_results(self.forward, self.reverse, n)

    def aggregate(
        self,
        *,
        direction: str | None = None,
        aggregate: str | None = None,
        lead_tau: float | None = None,
        surprise_tau: float | None = None,
        schema: str | None = None,
    ) -> ICNResult:
        """Materialise an :class:`ICNResult` from cached draws under updated aggregation."""
        agg_eff = aggregate if aggregate is not None else self.design.aggregate
        tau_eff = float(lead_tau) if lead_tau is not None else self.design.lead_tau
        surp_eff = float(surprise_tau) if surprise_tau is not None else self.design.surprise_tau
        schema_eff = schema if schema is not None else self.schema
        if agg_eff not in ("mean", "median", "trimmed"):
            raise ValueError(f"aggregate must be mean|median|trimmed, got {agg_eff!r}")
        if surp_eff < 0.0:
            raise ValueError(f"surprise_tau must be >= 0, got {surp_eff!r}")
        if schema_eff not in ("chronos", "normet"):
            raise ValueError(f"schema must be 'chronos' or 'normet', got {schema_eff!r}")
        dir_eff, merged = self._merged_dir(direction)
        eff_design = replace(
            self.design,
            direction=dir_eff,
            aggregate=agg_eff,
            lead_tau=tau_eff,
            surprise_tau=surp_eff,
        )
        return _assemble_icn_result(
            index=self.index,
            observed_arr=self.observed,
            merged=merged,
            design=eff_design,
            req_qs=self.quantiles,
            ext_pool=self.external_pool,
            schema=schema_eff,
            past_only_cols=self.past_only_cols,
        )

    def decompose_uncertainty(self, *, direction: str | None = None) -> Any:
        """Partition cached ICN variance into weather and anchor sources."""
        from ..core.uncertainty_types import UncDecomposition

        _, merged = self._merged_dir(direction)
        n = len(self.index)
        var_weather, var_model, var_interaction, var_total = (
            np.full(n, np.nan, dtype=float) for _ in range(4)
        )
        max_anchors = 0
        for h in range(n):
            a_vals, w_vals = merged.anchor_values.get(h), merged.mc_vars.get(h)
            if not a_vals or not w_vals:
                continue
            a_arr, w_arr = np.asarray(a_vals, dtype=float), np.asarray(w_vals, dtype=float)
            fin = np.isfinite(a_arr) & np.isfinite(w_arr)
            if not fin.any():
                continue
            af, wf = a_arr[fin], w_arr[fin]
            max_anchors = max(max_anchors, int(af.size))
            vw, vm = float(np.mean(wf)), float(np.var(af))
            var_weather[h], var_model[h], var_interaction[h], var_total[h] = vw, vm, 0.0, vw + vm
        return UncDecomposition(
            var_weather=var_weather,
            var_model=var_model,
            var_interaction=var_interaction,
            var_total=var_total,
            index=self.index,
            target=self.target,
            n_models=max(1, max_anchors),
            n_weather_draws=int(self.design.n_resamples),
            seed=int(self.design.seed),
            notes=[
                "Computed from cached ICNDrawBank draws via the exact Law of Total Variance (zero extra model forward passes).",
                "`model` measures across-anchor context-origin variance; `weather` measures mean within-anchor meteorological resampling variance.",
                "`interaction` is identically zero because each anchor draws nested resamples.",
            ],
        )

    def operating_window(
        self,
        df: pd.DataFrame | None = None,
        met_cols: Sequence[str] | None = None,
        *,
        direction: str | None = None,
        lead_bins: Sequence[int] | None = None,
        max_rc: float = 0.10,
        max_rho_lb: float = 0.15,
        nonlinear: bool = False,
        seed: int | None = None,
    ) -> pd.DataFrame:
        """Audit factual separability across horizon lead-time bins."""
        from ..core.separability import counterfactual_separability_audit

        dir_eff = self.design.direction if direction is None else direction
        if dir_eff not in ("forward", "reverse", "bidirectional"):
            raise ValueError(
                f"direction must be 'forward', 'reverse', or 'bidirectional', got {dir_eff!r}"
            )
        src = (
            (self.forward,)
            if dir_eff == "forward"
            else ((self.reverse,) if dir_eff == "reverse" else (self.forward, self.reverse))
        )
        dirs = [d for d in src if d is not None]
        cols_out = [
            "lead_start",
            "lead_end",
            "n_obs",
            "factual_rmse",
            "rc_score_linear",
            "interaction_rho_lb_raw",
            "interaction_rho_lb_log",
            "separable",
        ]
        bh = max(1, int(self.design.block_h))
        gap_start = max(0, int(self.design.gap_h))
        if lead_bins is None:
            step = max(1, (bh + 3) // 4)
            edges = sorted(
                {gap_start, *range(gap_start + step, gap_start + bh, step), gap_start + bh}
            )
        else:
            edges = [int(b) for b in lead_bins]
            if len(edges) < 2:
                raise ValueError("lead_bins must contain at least two sorted bin edges")
        if not dirs:
            return pd.DataFrame(columns=cols_out)

        met_list: list[str] = []
        X_full: np.ndarray | None = None
        if df is not None:
            df_al = df.reindex(self.index)
            met_list = (
                [c for c in met_cols if c in df_al.columns]
                if met_cols is not None
                else [
                    c
                    for c in df_al.columns
                    if c not in (self.target, "date") and pd.api.types.is_numeric_dtype(df_al[c])
                ]
            )
            if met_list:
                X_full = df_al[met_list].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

        seed_eff, nan, rows = self.design.seed if seed is None else int(seed), float("nan"), []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            by_hour: dict[int, list[float]] = {}
            for d_res in dirs:
                for h, pairs in d_res.factual_draws.items():
                    for val, lead in pairs:
                        if lo <= lead < hi and np.isfinite(val):
                            by_hour.setdefault(h, []).append(val)
            h_idx = sorted(h for h in by_hour if 0 <= h < len(self.observed))
            if not h_idx:
                rows.append(
                    {
                        "lead_start": lo,
                        "lead_end": hi,
                        "n_obs": 0,
                        "factual_rmse": nan,
                        "rc_score_linear": nan,
                        "interaction_rho_lb_raw": nan,
                        "interaction_rho_lb_log": nan,
                        "separable": False,
                    }
                )
                continue
            idx_arr = np.asarray(h_idx, dtype=int)
            yo, yf = (
                self.observed[idx_arr],
                np.asarray([float(np.mean(by_hour[h])) for h in h_idx], dtype=float),
            )
            ok = np.isfinite(yo) & np.isfinite(yf)
            X_bin = (
                X_full[idx_arr]
                if (X_full is not None and X_full.shape[1] > 0)
                else np.empty((len(idx_arr), 0), dtype=float)
            )
            if X_bin.shape[1] > 0:
                ok &= np.all(np.isfinite(X_bin), axis=1)
            n_obs_bin = int(ok.sum())
            rmse = float(np.sqrt(np.mean((yo[ok] - yf[ok]) ** 2))) if n_obs_bin else nan
            if n_obs_bin >= 10 and X_bin.shape[1] > 0:
                audit = counterfactual_separability_audit(
                    yo[ok],
                    yf[ok],
                    X_bin[ok],
                    nonlinear=nonlinear,
                    met_names=met_list,
                    n_boot=0,
                    seed=seed_eff,
                )
                rc, rho_raw, rho_log = (
                    float(audit["rc_score_linear"]),
                    float(audit["interaction_rho_lb_raw"]),
                    float(audit["interaction_rho_lb_log"]),
                )
                sep = bool(
                    np.isfinite(rc)
                    and rc <= max_rc
                    and np.isfinite(rho_raw)
                    and rho_raw <= max_rho_lb
                )
            else:
                rc = rho_raw = rho_log = nan
                sep = False
            rows.append(
                {
                    "lead_start": lo,
                    "lead_end": hi,
                    "n_obs": n_obs_bin,
                    "factual_rmse": rmse,
                    "rc_score_linear": rc,
                    "interaction_rho_lb_raw": rho_raw,
                    "interaction_rho_lb_log": rho_log,
                    "separable": sep,
                }
            )
        return pd.DataFrame(rows, columns=cols_out)

    def save(self, path: str | Path, *, metadata: Mapping[str, Any] | None = None) -> Path:
        """Persist raw :class:`ICNDrawBank` draws atomically with a checksummed manifest."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 3,
            "index_iso": [ts.isoformat() for ts in self.index],
            "index_tz": str(self.index.tz) if self.index.tz is not None else None,
            "index_freq": self.index.freqstr,
            "index_name": self.index.name,
            "observed": [_sanitise_float(v) for v in self.observed],
            "target": self.target,
            "design": dict(self.design.__dict__),
            "forward": _dir_to_json(self.forward) if self.forward is not None else None,
            "reverse": _dir_to_json(self.reverse) if self.reverse is not None else None,
            "quantiles": list(self.quantiles) if self.quantiles is not None else None,
            "external_pool": bool(self.external_pool),
            "schema": self.schema,
            "past_only_cols": list(self.past_only_cols),
        }
        manifest_meta: dict[str, Any] = {
            "kind": "icn_draw_bank",
            "bank_version": 3,
            "target": self.target,
            "n_rows": int(len(self.index)),
            "design": dict(self.design.__dict__),
            "design_hash": _design_hash(self.design),
            "quantiles": list(self.quantiles) if self.quantiles is not None else None,
            "external_pool": bool(self.external_pool),
            "schema": self.schema,
            "past_only_cols": list(self.past_only_cols),
            **(dict(metadata) if metadata else {}),
        }
        return _write_bank(out_path, payload, manifest_meta)

    @classmethod
    def load(cls, path: str | Path, *, verify: bool = True) -> ICNDrawBank:
        """Load an :class:`ICNDrawBank` previously written by :meth:`save`."""
        payload = _read_bank(path, verify=verify)
        idx = _bank_index(payload)
        return cls(
            index=idx,
            observed=np.asarray([_restore_float(v) for v in payload["observed"]], dtype=np.float64),
            target=str(payload["target"]),
            design=_design_from_json(payload["design"]),
            forward=_dir_from_json(payload["forward"])
            if payload.get("forward") is not None
            else None,
            reverse=_dir_from_json(payload["reverse"])
            if payload.get("reverse") is not None
            else None,
            quantiles=tuple(float(q) for q in payload["quantiles"])
            if payload.get("quantiles")
            else None,
            external_pool=bool(payload.get("external_pool", False)),
            schema=str(payload.get("schema", "chronos")),
            past_only_cols=tuple(str(c) for c in payload.get("past_only_cols", ())),
        )
