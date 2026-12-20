"""In-Context Normalisation (ICN) and meteorological attribution for Chronos."""

from __future__ import annotations

import gzip
import hashlib
import json
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NamedTuple, Protocol, TypeVar, runtime_checkable

import numpy as np
import pandas as pd

from ._quantile_math import quantile_grid_mean
from .estimator import _qname

__all__ = [
    "ICLPipeline",
    "BatchICLPipeline",
    "MultivariateICLPipeline",
    "ICNDesign",
    "MetPool",
    "ICNResult",
    "ICNDrawBank",
    "ChronosICLPipeline",
    "ChronosMultivariateICLPipeline",
    "Chronos2ICLPipeline",
    "Chronos2MultivariateICLPipeline",
    "build_icn_draw_bank",
    "debias_icn_residuals",
    "decompose_icn_uncertainty",
    "icn_decompose",
    "normalise_in_context",
    "normalise_in_context_multivariate",
    "normalise_in_context_multisite",
]

_T = TypeVar("_T")
_DEFAULT_DIST_QUANTILES: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95)
_CALENDAR_COLS = frozenset(("hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"))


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
class ICNDesign:
    """In-context normalisation design axes (intervention, pool, windowing, aggregation, pairing)."""

    intervene: str = "future_only"
    pool: str = "record_trajectory"
    gap_h: int = 0
    block_h: int = 168
    stride: int = 168
    direction: str = "forward"
    context_length: int = 2048
    aggregate: str = "trimmed"
    lead_tau: float = 0.0
    n_resamples: int = 20
    seed: int = 0
    min_context: int | None = None
    support_min_frac: float = 0.5
    log_transform: bool = False
    surprise_tau: float = 0.0
    paired_mode: str = "auto"
    point_estimate: str = "median"

    def __post_init__(self) -> None:
        checks = (
            ("intervene", ("future_only", "past_future"), "future_only|past_future"),
            (
                "pool",
                ("record_pointwise", "record_trajectory", "climatology"),
                "record_pointwise|record_trajectory|climatology",
            ),
            ("direction", ("forward", "reverse", "bidirectional"), "forward|reverse|bidirectional"),
            ("aggregate", ("mean", "median", "trimmed", "quantile_mean"), "mean|median|trimmed"),
            (
                "paired_mode",
                ("auto", "additive", "ratio", "log_ratio", "rank"),
                "auto|additive|ratio|log_ratio|rank",
            ),
            ("point_estimate", ("median", "quantile_mean"), "median|quantile_mean"),
        )
        for attr, allowed, label in checks:
            if (val := getattr(self, attr)) not in allowed:
                raise ValueError(f"{attr} must be {label}, got {val!r}")
        if self.intervene == "past_future":
            warnings.warn(
                "ICNDesign(intervene='past_future') is deprecated because resampling past context "
                "meteorology destroys in-context weather conditioning; use intervene='future_only' "
                "(the default).",
                DeprecationWarning,
                stacklevel=2,
            )
        if self.min_context is not None and self.min_context <= 0:
            raise ValueError(f"min_context must be positive or None, got {self.min_context}")
        if not 0.0 <= self.support_min_frac <= 1.0:
            raise ValueError(f"support_min_frac must be in [0, 1], got {self.support_min_frac}")
        if float(self.surprise_tau) < 0.0:
            raise ValueError(f"surprise_tau must be >= 0, got {self.surprise_tau}")

    @classmethod
    def v1(cls, **overrides: Any) -> ICNDesign:
        """Frozen ICN-v1 preset (2026-11-16), with optional field overrides."""
        params: dict[str, Any] = {
            "intervene": "future_only",
            "pool": "record_trajectory",
            "gap_h": 0,
            "block_h": 336,
            "stride": 168,
            "direction": "bidirectional",
            "context_length": 2048,
            "aggregate": "trimmed",
            "lead_tau": 0.0,
            "n_resamples": 5,
            "seed": 0,
            "min_context": None,
            "support_min_frac": 0.5,
            "log_transform": False,
        }
        params.update(overrides)
        return cls(**params)


def _reverse_frame(df: pd.DataFrame) -> pd.DataFrame:
    rev = df.iloc[::-1].copy()
    rev.index = df.index[::-1]
    return rev


def _run_directions(
    direction: str,
    data: Any,
    ext_pool: MetPool | None,
    rev_data: Callable[[Any], Any],
    runner: Callable[[Any, MetPool | None], _T],
) -> tuple[_T | None, _T | None]:
    fwd = runner(data, ext_pool) if direction in ("forward", "bidirectional") else None
    rev = (
        runner(rev_data(data), ext_pool.reversed() if ext_pool is not None else None)
        if direction in ("reverse", "bidirectional")
        else None
    )
    return fwd, rev


@dataclass
class MetPool:
    """Counterfactual weather reservoir with calendar-aligned sampling and support gating."""

    df: pd.DataFrame
    met_cols: list[str]

    @classmethod
    def from_frame(cls, df: pd.DataFrame, met_cols: Sequence[str] | None = None) -> MetPool:
        """Construct a :class:`MetPool` from a datetime-indexed or ``date``-column frame."""
        work = df.copy()
        if not isinstance(work.index, pd.DatetimeIndex):
            if "date" in work.columns:
                work = work.set_index("date")
            work.index = pd.to_datetime(work.index)
        work = work.sort_index()
        if met_cols is None:
            cols = [c for c in work.columns if pd.api.types.is_numeric_dtype(work[c])]
        else:
            cols = list(met_cols)
            missing = [c for c in cols if c not in work.columns]
            if missing:
                raise KeyError(f"pool columns absent from frame: {missing}")
        return cls(df=work[cols].copy(), met_cols=cols)

    def reversed(self) -> MetPool:
        """Return a time-reversed copy for reverse-direction ICN passes."""
        return MetPool(df=_reverse_frame(self.df), met_cols=list(self.met_cols))

    def sample_pointwise(self, length: int, rng: np.random.Generator) -> pd.DataFrame:
        """Independent per-hour draws (breaks temporal joint structure)."""
        return (
            self.df.iloc[rng.integers(0, len(self.df), size=length)]
            .reset_index(drop=True)
            .set_index(pd.date_range("2000-01-01", periods=length, freq="h"))
        )

    def sample_trajectory(self, length: int, rng: np.random.Generator) -> pd.DataFrame:
        """One contiguous block drawn from the record (preserves joint weather)."""
        if length > len(self.df):
            raise ValueError(f"pool length {len(self.df)} < requested {length}")
        start = rng.integers(0, len(self.df) - length + 1)
        return self.df.iloc[start : start + length].copy()

    def sample_climatology(
        self, around: pd.Timestamp, length: int, rng: np.random.Generator, window_days: int = 15
    ) -> pd.DataFrame:
        """Draw a contiguous block whose start falls within ``window_days`` of ``around``'s day-of-year."""
        doy = int(around.strftime("%j"))
        lo, hi = (doy - window_days) % 365, (doy + window_days) % 365
        positions = np.arange(len(self.df) - length + 1)
        rec_doy = self.df.index.to_series().dt.dayofyear.to_numpy()[: len(positions)]
        candidates = positions[
            (rec_doy >= lo) & (rec_doy <= hi) if lo <= hi else (rec_doy >= lo) | (rec_doy <= hi)
        ]
        if len(candidates) == 0:
            return self.sample_trajectory(length, rng)
        start = int(candidates[rng.integers(0, len(candidates))])
        return self.df.iloc[start : start + length].copy()

    def support_check(
        self, future_met: pd.DataFrame, k: int = 25
    ) -> tuple[float, dict[str, float]]:
        """Fraction of numeric ``(hour, variable)`` cells inside the pool's observed range."""
        lo, hi = self.df[self.met_cols].min(), self.df[self.met_cols].max()
        per_col: dict[str, float] = {}
        total = inside = 0
        for c in self.met_cols:
            if not (
                pd.api.types.is_numeric_dtype(self.df[c])
                and pd.api.types.is_numeric_dtype(future_met[c])
            ):
                continue
            vals = future_met[c].to_numpy(dtype=float)
            ok = np.isfinite(vals) & (vals >= lo[c]) & (vals <= hi[c])
            per_col[c] = float(ok.mean()) if len(ok) else 0.0
            total += len(ok)
            inside += int(ok.sum())
        return (inside / total) if total else 1.0, per_col


class _DirResult(NamedTuple):
    """Per-orientation raw ICN draw accumulator."""

    level_draws: dict[int, list[tuple[float, int]]]
    paired_draws: dict[int, list[tuple[float, int]]]
    anchor_count: dict[int, int]
    anchor_values: dict[int, list[float]]
    mc_vars: dict[int, list[float]]
    low_support: list[tuple[int, float]]
    quantile_draws: dict[float, dict[int, list[tuple[float, int]]]]
    paired_quantile_draws: dict[float, dict[int, list[tuple[float, int]]]]
    factual_errors: dict[int, list[float]]
    factual_draws: dict[int, list[tuple[float, int]]]


@dataclass
class ICNResult:
    """Outputs of an ICN run (level, paired, weather effect, spread, coverage, quantiles, diagnostics)."""

    level: pd.Series
    paired: pd.Series
    weather_effect: pd.Series
    spread_by_source: pd.DataFrame
    hour_contrib: pd.Series
    diagnostics: dict[str, Any] = field(default_factory=dict)
    observed: pd.Series | None = None
    quantiles: pd.DataFrame | None = None
    paired_quantiles: pd.DataFrame | None = None
    factual: pd.Series | None = None

    def to_normet_frame(
        self, estimate: str = "level", *, include_factual: bool = False
    ) -> pd.DataFrame:
        """Convert the result onto :func:`normet.normalise`'s ``observed/normalised/qNNN`` schema."""
        if estimate not in ("level", "paired"):
            raise ValueError(f"estimate must be 'level' or 'paired', got {estimate!r}")
        if self.observed is None:
            raise ValueError("ICNResult has no `observed` series to build a normet frame")
        idx = self.observed.index
        out = pd.DataFrame(
            {
                "observed": self.observed.to_numpy(),
                "normalised": (self.level if estimate == "level" else self.paired).to_numpy(),
            },
            index=pd.Index(idx, name="date"),
        )
        q_src = self.quantiles if estimate == "level" else self.paired_quantiles
        if q_src is not None:
            for col in q_src.columns:
                out[col] = q_src[col].reindex(idx).to_numpy()
        if include_factual and self.factual is not None:
            out["factual"] = self.factual.reindex(idx).to_numpy()
        return out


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
        if agg_eff not in ("mean", "median", "trimmed", "quantile_mean"):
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
        return decompose_icn_uncertainty(self, direction=direction)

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
        from ..analysis.diagnostics import counterfactual_separability_audit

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
        if lead_bins is None:
            step = max(1, (bh + 3) // 4)
            edges = sorted({0, *range(step, bh, step), bh})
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

    def save(self, path: str | Path) -> Path:
        """Persist raw :class:`ICNDrawBank` draws to a gzip-compressed JSON file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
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
        with gzip.open(out_path, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh, allow_nan=False)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> ICNDrawBank:
        """Load an :class:`ICNDrawBank` previously written by :meth:`save`."""
        with gzip.open(Path(path), "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        index_name, index_freq, index_tz = (
            payload.get("index_name"),
            payload.get("index_freq"),
            payload.get("index_tz"),
        )
        idx = (
            pd.DatetimeIndex(pd.to_datetime(payload["index_iso"], utc=True))
            .tz_convert(index_tz)
            .rename(index_name)
            if index_tz is not None
            else pd.DatetimeIndex(payload["index_iso"], name=index_name)
        )
        if index_freq is not None:
            try:
                idx = pd.DatetimeIndex(idx, freq=index_freq).rename(index_name)
            except Exception:
                pass
        return cls(
            index=idx,
            observed=np.asarray([_restore_float(v) for v in payload["observed"]], dtype=np.float64),
            target=str(payload["target"]),
            design=ICNDesign(**dict(payload["design"])),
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


def _sanitise_float(v: float) -> float | None:
    fv = float(v)
    return fv if np.isfinite(fv) else None


def _restore_float(v: Any) -> float:
    return float("nan") if v is None else float(v)


def _enc_pairs(m: Mapping[int, list[tuple[float, int]]]) -> dict[str, list[list[Any]]]:
    return {
        str(h): [[_sanitise_float(v), int(lead)] for v, lead in items] for h, items in m.items()
    }


def _dec_pairs(m: Mapping[str, Any]) -> dict[int, list[tuple[float, int]]]:
    return {int(h): [(_restore_float(v), int(lead)) for v, lead in items] for h, items in m.items()}


def _enc_vals(m: Mapping[int, list[float]]) -> dict[str, list[float | None]]:
    return {str(h): [_sanitise_float(v) for v in vals] for h, vals in m.items()}


def _dec_vals(m: Mapping[str, Any]) -> dict[int, list[float]]:
    return {int(h): [_restore_float(v) for v in vals] for h, vals in m.items()}


def _dir_to_json(r: _DirResult) -> dict[str, Any]:
    return {
        "level_draws": _enc_pairs(r.level_draws),
        "paired_draws": _enc_pairs(r.paired_draws),
        "anchor_count": {str(h): int(c) for h, c in r.anchor_count.items()},
        "anchor_values": _enc_vals(r.anchor_values),
        "mc_vars": _enc_vals(r.mc_vars),
        "low_support": [[int(a), _sanitise_float(x)] for a, x in r.low_support],
        "quantile_draws": {str(q): _enc_pairs(hm) for q, hm in r.quantile_draws.items()},
        "paired_quantile_draws": {
            str(q): _enc_pairs(hm) for q, hm in r.paired_quantile_draws.items()
        },
        "factual_errors": _enc_vals(r.factual_errors),
        "factual_draws": _enc_pairs(r.factual_draws),
    }


def _dir_from_json(d: Mapping[str, Any]) -> _DirResult:
    return _DirResult(
        level_draws=_dec_pairs(d["level_draws"]),
        paired_draws=_dec_pairs(d["paired_draws"]),
        anchor_count={int(h): int(c) for h, c in d["anchor_count"].items()},
        anchor_values=_dec_vals(d["anchor_values"]),
        mc_vars=_dec_vals(d["mc_vars"]),
        low_support=[(int(a), _restore_float(x)) for a, x in d["low_support"]],
        quantile_draws={float(q): _dec_pairs(hm) for q, hm in d["quantile_draws"].items()},
        paired_quantile_draws={
            float(q): _dec_pairs(hm) for q, hm in d["paired_quantile_draws"].items()
        },
        factual_errors=_dec_vals(d.get("factual_errors", {})),
        factual_draws=_dec_pairs(d.get("factual_draws", {})),
    )


def decompose_icn_uncertainty(bank: ICNDrawBank, *, direction: str | None = None) -> Any:
    """Zero-inference Law-of-Total-Variance decomposition over cached :class:`ICNDrawBank` draws."""
    from ..analysis.uncertainty import UncDecomposition

    _, merged = bank._merged_dir(direction)
    n = len(bank.index)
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
        index=bank.index,
        target=bank.target,
        n_models=max(1, max_anchors),
        n_weather_draws=int(bank.design.n_resamples),
        seed=int(bank.design.seed),
        notes=[
            "Computed from cached ICNDrawBank draws via the exact Law of Total Variance (zero extra model forward passes).",
            "`model` measures across-anchor context-origin variance; `weather` measures mean within-anchor meteorological resampling variance.",
            "`interaction` is identically zero because each anchor draws nested resamples.",
        ],
    )


def _uniform_horizon(
    items: Sequence[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]], name: str
) -> int:
    horizons = {len(future) for _, _, future in items}
    if len(horizons) != 1:
        raise ValueError(f"{name} requires uniform horizons, got {sorted(horizons)}")
    return int(horizons.pop())


class ChronosICLPipeline:
    """Bridge :class:`ChronosEstimator` to :class:`ICLPipeline` / :class:`BatchICLPipeline`."""

    def __init__(
        self, estimator: Any, *, cross_learning: bool = False, past_only_cols: Sequence[str] = ()
    ) -> None:
        self.estimator = estimator
        self.cross_learning = bool(cross_learning)
        self.past_only_cols = tuple(str(c) for c in past_only_cols)

    def _run_blocks(
        self,
        items: Sequence[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]],
        cols: list[str],
        horizon: int,
    ) -> np.ndarray:
        prepared = [
            (np.asarray(hist, dtype=np.float64), past, future[cols]) for hist, past, future in items
        ]
        if self.past_only_cols:
            return self.estimator._forecast_blocks(
                prepared,
                cols,
                horizon,
                past_only_cols=self.past_only_cols,
                cross_learning=self.cross_learning,
            )
        if self.cross_learning:
            return self.estimator._forecast_blocks(prepared, cols, horizon, cross_learning=True)
        return self.estimator._forecast_blocks(prepared, cols, horizon)

    def forecast(
        self,
        target_history: np.ndarray,
        past: pd.DataFrame,
        future_met: pd.DataFrame,
        cols: list[str],
        target: str,
    ) -> np.ndarray:
        if (h := len(future_met)) == 0:
            return np.empty(0, dtype=np.float64)
        return self._run_blocks([(target_history, past, future_met)], cols, h)[
            0, self.estimator._q_index(0.5), :
        ].astype(np.float64)

    def forecast_batch(
        self,
        items: Sequence[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]],
        cols: list[str],
        target: str,
    ) -> np.ndarray:
        """Batch-evaluate uniform-horizon items, returning ``(n, H)``."""
        if not items:
            return np.empty((0, 0), dtype=np.float64)
        if (h := _uniform_horizon(items, "forecast_batch")) == 0:
            return np.empty((len(items), 0), dtype=np.float64)
        return self._run_blocks(items, cols, h)[:, self.estimator._q_index(0.5), :].astype(
            np.float64
        )

    def forecast_quantiles_batch(
        self,
        items: Sequence[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]],
        cols: list[str],
        target: str,
        quantiles: Sequence[float],
    ) -> np.ndarray:
        """Batch-evaluate uniform-horizon items for multiple quantile levels ``(n, Q, H)``."""
        if not items:
            return np.empty((0, len(quantiles), 0), dtype=np.float64)
        if (h := _uniform_horizon(items, "forecast_quantiles_batch")) == 0:
            return np.empty((len(items), len(quantiles), 0), dtype=np.float64)
        q_idx = [self.estimator._q_index(float(q)) for q in quantiles]
        return self._run_blocks(items, cols, h)[:, q_idx, :].astype(np.float64)


class ChronosMultivariateICLPipeline:
    """Adapter executing joint multivariate Chronos predictions for ICN."""

    def __init__(
        self, estimator: Any, *, cross_learning: bool = False, past_only_cols: Sequence[str] = ()
    ) -> None:
        self.estimator = estimator
        self.cross_learning = bool(cross_learning)
        self.past_only_cols = tuple(str(c) for c in past_only_cols)

    def forecast_multivariate_batch(
        self,
        items: Sequence[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]],
        cols: list[str],
        targets: Sequence[str],
        quantiles: Sequence[float] | None = None,
    ) -> np.ndarray:
        n_var = len(targets)
        if not items:
            return np.empty(
                (0, n_var, 0) if quantiles is None else (0, n_var, len(quantiles), 0),
                dtype=np.float64,
            )
        if (h := _uniform_horizon(items, "forecast_multivariate_batch")) == 0:
            return np.empty(
                (len(items), n_var, 0)
                if quantiles is None
                else (len(items), n_var, len(quantiles), 0),
                dtype=np.float64,
            )
        inputs: list[dict[str, Any]] = []
        for hist, past, future in items:
            stacked = np.asarray(hist, dtype=np.float32)
            if stacked.ndim != 2 or stacked.shape[0] != n_var:
                raise ValueError(f"Expected target_history shape ({n_var}, T), got {stacked.shape}")
            for row in stacked:
                self.estimator._check_context(row)
            inputs.append(
                self.estimator._make_input(
                    stacked, past, future[cols], cols, past_only_cols=self.past_only_cols
                )
                if self.past_only_cols
                else self.estimator._make_input(stacked, past, future[cols], cols)
            )
        raw = (
            self.estimator._predict_raw(inputs, h, cross_learning=True)
            if self.cross_learning
            else self.estimator._predict_raw(inputs, h)
        )
        if len(raw) != len(items):
            raise RuntimeError(f"pipeline returned {len(raw)} forecasts for {len(items)} inputs")
        blocks = np.stack(raw, axis=0)
        if blocks.shape[1] != n_var:
            raise RuntimeError(f"Expected {n_var} variates from pipeline, got {blocks.shape[1]}")
        if quantiles is None:
            return blocks[:, :, self.estimator._q_index(0.5), :].astype(np.float64)
        return blocks[:, :, [self.estimator._q_index(float(q)) for q in quantiles], :].astype(
            np.float64
        )


Chronos2ICLPipeline = ChronosICLPipeline
Chronos2MultivariateICLPipeline = ChronosMultivariateICLPipeline


def _aggregate(
    items: list[tuple[float, int]],
    mode: str,
    lead_tau: float,
    *,
    surprise_errors: Sequence[float] | None = None,
    surprise_tau: float = 0.0,
) -> float:
    """Aggregate ``(value, lead)`` draws with lead-time and optional surprise weighting."""
    if not items:
        return float("nan")
    vals = np.asarray([v for v, _ in items], dtype=float)
    if not np.all(np.isfinite(vals)):
        return float("nan")
    log_w = np.zeros_like(vals)
    if lead_tau and lead_tau > 0:
        log_w = log_w - np.asarray([float(lead) for _, lead in items], dtype=float) / float(
            lead_tau
        )
    if (
        surprise_tau
        and surprise_tau > 0.0
        and surprise_errors
        and len(items) % len(surprise_errors) == 0
    ):
        err_arr = np.repeat(
            np.asarray(surprise_errors, dtype=float), len(items) // len(surprise_errors)
        )
        log_w = log_w + np.where(np.isfinite(err_arr), -((err_arr / float(surprise_tau)) ** 2), 0.0)
    finite_lw = np.isfinite(log_w)
    w = (
        np.exp(np.where(finite_lw, log_w - float(np.max(log_w[finite_lw])), -np.inf))
        if bool(finite_lw.any())
        else np.ones_like(vals)
    )
    w_sum = float(w.sum())
    w = (
        (np.ones_like(vals) / float(len(vals)))
        if (not np.isfinite(w_sum) or w_sum <= 0.0)
        else (w / w_sum)
    )
    if mode == "mean":
        return float(np.sum(w * vals))
    if mode == "median":
        order = np.argsort(vals, kind="stable")
        return float(vals[order][np.searchsorted(np.cumsum(w[order]), 0.5 - 1e-12, side="left")])
    lo, hi = np.percentile(vals, [10, 90])
    sel = (vals >= lo) & (vals <= hi)
    return (
        float(np.sum((w[sel] / w[sel].sum()) * vals[sel]))
        if (sel.sum() > 0 and float(w[sel].sum()) > 0.0)
        else float(np.sum(w * vals))
    )


class _PendingAnchor(NamedTuple):
    start: int
    end: int
    factual_item: tuple[np.ndarray, pd.DataFrame, pd.DataFrame]
    cf_items: list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]]


class _PreparedSiteAnchor(NamedTuple):
    site: str
    start: int
    end: int
    obs_seg: np.ndarray
    z_obs_seg: np.ndarray
    factual_item: tuple[np.ndarray, pd.DataFrame, pd.DataFrame]
    cf_items: list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]]


def _design_hash(design: ICNDesign) -> str:
    d = dict(design.__dict__)
    if float(d.get("surprise_tau", 0.0)) == 0.0:
        d.pop("surprise_tau", None)
    if d.get("paired_mode", "auto") == "auto":
        d.pop("paired_mode", None)
    if d.get("point_estimate", "median") == "median":
        d.pop("point_estimate", None)
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode("utf-8")).hexdigest()[
        :12
    ]


def _resolve_dist_quantiles(pipeline: Any) -> tuple[float, ...]:
    src = getattr(getattr(pipeline, "estimator", None), "_quantiles", None)
    if src is None:
        src = getattr(pipeline, "quantile_levels", None)
    if src is not None:
        cleaned = tuple(sorted({float(q) for q in src if 0.0 <= float(q) <= 1.0}))
        if len(cleaned) >= 2:
            return cleaned
    return _DEFAULT_DIST_QUANTILES


def _trapezoidal_quantile_mean(q_vals: np.ndarray, q_levels: np.ndarray) -> np.ndarray:
    """``E[Y | X]`` from predictive quantiles: trapezoid between knots, exponential tails beyond.

    Integrating only over ``[q_0, q_K]`` would give the truncated mean. That drops
    5% of the mass in each tail on the default 0.05-0.95 grid, about -10% for a
    lognormal with sigma 0.8. See :mod:`normet.foundation._quantile_math`.
    """
    return quantile_grid_mean(q_vals, q_levels)


def _enforce_monotone_quantiles(q_vals: np.ndarray, q_levels: np.ndarray) -> np.ndarray:
    """Enforce non-decreasing quantiles outward from the median along axis -2."""
    out = np.asarray(q_vals, dtype=float).copy()
    mid = int(np.argmin(np.abs(np.asarray(q_levels, dtype=float) - 0.5)))
    if mid > 0:
        out[..., : mid + 1, :] = np.minimum.accumulate(
            out[..., : mid + 1, :][..., ::-1, :], axis=-2
        )[..., ::-1, :]
    out[..., mid:, :] = np.maximum.accumulate(out[..., mid:, :], axis=-2)
    return out


def _rank_transport_anchor(
    obs_seg: np.ndarray,
    fact_q: np.ndarray,
    cf_q: np.ndarray,
    q_levels: np.ndarray,
    *,
    non_negative: bool = False,
) -> np.ndarray:
    """Rank-preserving quantile transport from factual quantiles onto counterfactual draws."""
    fq_all, cq_all = (
        _enforce_monotone_quantiles(fact_q, q_levels),
        _enforce_monotone_quantiles(cf_q, q_levels),
    )
    out, ql = np.full(len(obs_seg), np.nan, dtype=float), np.asarray(q_levels, dtype=float)
    for j in range(len(obs_seg)):
        y, fq = float(obs_seg[j]), fq_all[:, j]
        if not (np.isfinite(y) and np.all(np.isfinite(fq))):
            continue
        iqr_f = float(np.interp(0.75, ql, fq) - np.interp(0.25, ql, fq))
        if iqr_f <= 1e-9:
            iqr_f = float(fq[-1] - fq[0])
        vals: list[float] = []
        if fq[0] <= y <= fq[-1]:
            eq = np.flatnonzero(fq == y)
            u = (
                float(0.5 * (ql[eq[0]] + ql[eq[-1]]))
                if eq.size > 1
                else float(np.interp(y, fq, ql))
            )
            vals = [
                float(np.interp(u, ql, cq_all[k, :, j]))
                for k in range(cq_all.shape[0])
                if np.all(np.isfinite(cq_all[k, :, j]))
            ]
        else:
            for k in range(cq_all.shape[0]):
                cq = cq_all[k, :, j]
                if not np.all(np.isfinite(cq)):
                    continue
                iqr_c = float(np.interp(0.75, ql, cq) - np.interp(0.25, ql, cq))
                if iqr_c <= 1e-9:
                    iqr_c = float(cq[-1] - cq[0])
                sr = (
                    float(np.clip(iqr_c / iqr_f, 0.25, 4.0))
                    if (iqr_f > 1e-9 and iqr_c > 0.0)
                    else 1.0
                )
                vals.append(
                    float(
                        (cq[-1] + sr * (y - fq[-1])) if y > fq[-1] else (cq[0] + sr * (y - fq[0]))
                    )
                )
        if vals:
            mv = float(np.mean(vals))
            out[j] = max(mv, 0.0) if (non_negative and np.isfinite(mv)) else mv
    return out


def _empty_dir_result(quantiles: tuple[float, ...] | None) -> _DirResult:
    qs = quantiles or ()
    return _DirResult({}, {}, {}, {}, {}, [], {q: {} for q in qs}, {q: {} for q in qs}, {}, {})


def _mirror_map(m: Mapping[int, _T], n: int) -> dict[int, _T]:
    return {n - 1 - h: v for h, v in m.items()}


def _mirror_dir_result(r: _DirResult, n: int) -> _DirResult:
    """Mirror reversed-frame hour indices back onto the original orientation."""
    return _DirResult(
        _mirror_map(r.level_draws, n),
        _mirror_map(r.paired_draws, n),
        _mirror_map(r.anchor_count, n),
        _mirror_map(r.anchor_values, n),
        _mirror_map(r.mc_vars, n),
        [(n - 1 - a, x) for a, x in r.low_support],
        {q: _mirror_map(hm, n) for q, hm in r.quantile_draws.items()},
        {q: _mirror_map(hm, n) for q, hm in r.paired_quantile_draws.items()},
        _mirror_map(r.factual_errors, n),
        _mirror_map(r.factual_draws, n),
    )


def _merge_list_map(a: dict[int, list[Any]], b: dict[int, list[Any]]) -> dict[int, list[Any]]:
    out = {h: list(v) for h, v in a.items()}
    for h, vals in b.items():
        out.setdefault(h, []).extend(vals)
    return out


def _merge_nested_map(
    a: dict[float, dict[int, list[tuple[float, int]]]],
    b: dict[float, dict[int, list[tuple[float, int]]]],
) -> dict[float, dict[int, list[tuple[float, int]]]]:
    out = {q: {h: list(v) for h, v in hm.items()} for q, hm in a.items()}
    for q, hm in b.items():
        dst = out.setdefault(q, {})
        for h, vals in hm.items():
            dst.setdefault(h, []).extend(vals)
    return out


def _merge_dir_results(fwd: _DirResult, revr: _DirResult, n: int) -> _DirResult:
    """Combine forward and reversed orientation results onto original hour indices."""
    rev = _mirror_dir_result(revr, n)
    keys = set(fwd.anchor_count) | set(rev.anchor_count)
    return _DirResult(
        _merge_list_map(fwd.level_draws, rev.level_draws),
        _merge_list_map(fwd.paired_draws, rev.paired_draws),
        {h: fwd.anchor_count.get(h, 0) + rev.anchor_count.get(h, 0) for h in keys},
        _merge_list_map(fwd.anchor_values, rev.anchor_values),
        _merge_list_map(fwd.mc_vars, rev.mc_vars),
        [*fwd.low_support, *rev.low_support],
        _merge_nested_map(fwd.quantile_draws, rev.quantile_draws),
        _merge_nested_map(fwd.paired_quantile_draws, rev.paired_quantile_draws),
        _merge_list_map(fwd.factual_errors, rev.factual_errors),
        _merge_list_map(fwd.factual_draws, rev.factual_draws),
    )


def _aggregate_quantile_map(
    q_map: dict[float, dict[int, list[tuple[float, int]]]],
    req_qs: tuple[float, ...],
    n: int,
    index: pd.DatetimeIndex,
    aggregate_mode: str,
    lead_tau: float,
    *,
    factual_errors: dict[int, list[float]] | None = None,
    surprise_tau: float = 0.0,
) -> pd.DataFrame:
    data: dict[str, np.ndarray] = {}
    for q in req_qs:
        arr = np.full(n, np.nan)
        for h, draws in q_map.get(q, {}).items():
            if draws:
                arr[h] = _aggregate(
                    draws,
                    aggregate_mode,
                    lead_tau,
                    surprise_errors=factual_errors.get(h) if factual_errors is not None else None,
                    surprise_tau=surprise_tau,
                )
        data[_qname(q)] = arr
    return pd.DataFrame(data, index=index)


def _assemble_icn_result(
    *,
    index: pd.DatetimeIndex,
    observed_arr: np.ndarray,
    merged: _DirResult,
    design: ICNDesign,
    req_qs: tuple[float, ...] | None,
    ext_pool: bool,
    schema: str,
    past_only_cols: Sequence[str] = (),
) -> ICNResult:
    n = len(index)
    level_vals, paired_vals, factual_vals, mc_spread = (np.full(n, np.nan) for _ in range(4))
    contrib_arr = np.zeros(n, dtype=int)
    for h in range(n):
        errs_h = merged.factual_errors.get(h)
        if merged.level_draws.get(h):
            level_vals[h] = _aggregate(
                merged.level_draws[h],
                design.aggregate,
                design.lead_tau,
                surprise_errors=errs_h,
                surprise_tau=design.surprise_tau,
            )
            if merged.mc_vars.get(h):
                mc_spread[h] = float(np.sqrt(np.mean(merged.mc_vars[h])))
        if merged.paired_draws.get(h):
            paired_vals[h] = _aggregate(
                merged.paired_draws[h],
                design.aggregate,
                design.lead_tau,
                surprise_errors=errs_h,
                surprise_tau=design.surprise_tau,
            )
        if merged.factual_draws.get(h):
            factual_vals[h] = _aggregate(
                merged.factual_draws[h],
                design.aggregate,
                design.lead_tau,
                surprise_errors=errs_h,
                surprise_tau=design.surprise_tau,
            )
        if h in merged.anchor_count:
            contrib_arr[h] = merged.anchor_count[h]

    q_frame = (
        _aggregate_quantile_map(
            merged.quantile_draws,
            req_qs,
            n,
            index,
            design.aggregate,
            design.lead_tau,
            factual_errors=merged.factual_errors,
            surprise_tau=design.surprise_tau,
        )
        if req_qs is not None
        else None
    )
    pq_frame = (
        _aggregate_quantile_map(
            merged.paired_quantile_draws,
            req_qs,
            n,
            index,
            design.aggregate,
            design.lead_tau,
            factual_errors=merged.factual_errors,
            surprise_tau=design.surprise_tau,
        )
        if req_qs is not None
        else None
    )
    diagnostics: dict[str, Any] = {
        "design": dict(design.__dict__),
        "design_hash": _design_hash(design),
        "n_anchors": int(np.count_nonzero(contrib_arr)),
        "uncovered_hours": int(np.count_nonzero(contrib_arr == 0)),
        "schema": schema,
        "min_context": design.min_context,
        "low_support": list(merged.low_support),
        "external_pool": ext_pool,
    }
    if past_only_cols:
        diagnostics["past_only_covariates"] = list(past_only_cols)
    return ICNResult(
        level=pd.Series(
            level_vals, index=index, name="normalised" if schema == "normet" else "level"
        ),
        paired=pd.Series(paired_vals, index=index, name="paired"),
        weather_effect=pd.Series(observed_arr - level_vals, index=index, name="weather_effect"),
        spread_by_source=pd.DataFrame(
            {"anchor": _anchor_spread(merged.anchor_values, n), "mc": mc_spread}, index=index
        ),
        hour_contrib=pd.Series(contrib_arr, index=index, name="hour_contrib"),
        diagnostics=diagnostics,
        observed=pd.Series(observed_arr, index=index, name="observed"),
        quantiles=q_frame,
        paired_quantiles=pq_frame,
        factual=pd.Series(factual_vals, index=index, name="factual"),
    )


class _QuantilePlan(NamedTuple):
    req_qs: tuple[float, ...] | None
    ask_qs: list[float]
    i50_ask: int
    dist_idx: list[int]
    dist_q_arr: np.ndarray


def _resolve_quantile_plan(
    schema: str,
    quantiles: Sequence[float] | None,
    pipe: Any,
    design: ICNDesign,
    *,
    multivariate: bool = False,
) -> _QuantilePlan:
    if schema not in ("chronos", "normet"):
        raise ValueError(f"schema must be 'chronos' or 'normet', got {schema!r}")
    req_qs: tuple[float, ...] | None = None
    if quantiles is not None:
        req_qs = tuple(dict.fromkeys(float(q) for q in quantiles))
        if not req_qs:
            raise ValueError("quantiles must not be empty")
        for q in req_qs:
            if not (0.0 <= q <= 1.0):
                raise ValueError(f"Quantile must be in [0, 1]: got {q}")
    need_dist = (design.point_estimate == "quantile_mean") or (design.paired_mode == "rank")
    if req_qs is None and not need_dist:
        return _QuantilePlan(None, [], 0, [], np.empty(0, dtype=float))
    if not multivariate and not hasattr(pipe, "forecast_quantiles_batch"):
        reason = (
            "`quantiles`"
            if req_qs is not None
            else f"point_estimate={design.point_estimate!r} / paired_mode={design.paired_mode!r}"
        )
        raise TypeError(
            f"pipeline {type(pipe).__name__} does not implement forecast_quantiles_batch required for {reason}"
        )
    if multivariate and not hasattr(pipe, "forecast_multivariate_batch"):
        raise TypeError(
            f"pipeline {type(pipe).__name__} does not implement forecast_multivariate_batch"
        )
    dist_qs = _resolve_dist_quantiles(pipe) if need_dist else ()
    ask_qs = sorted({*(req_qs or ()), 0.5, *dist_qs})
    return _QuantilePlan(
        req_qs,
        ask_qs,
        ask_qs.index(0.5),
        [ask_qs.index(q) for q in dist_qs],
        np.asarray(dist_qs, dtype=float),
    )


def _resolve_met_cols(
    estimator: Any,
    df: pd.DataFrame,
    target: str | Sequence[str],
    met_features: list[str] | None,
    past_only_covariates: Sequence[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    raw_past = list(
        dict.fromkeys(
            str(c)
            for c in (
                past_only_covariates
                if past_only_covariates is not None
                else (getattr(estimator, "past_only_covariates", None) or ())
            )
        )
    )
    if raw_past:
        missing_po = [c for c in raw_past if c not in df.columns]
        if missing_po:
            raise KeyError(f"past-only covariate columns absent from frame: {missing_po}")
        targets = {target} if isinstance(target, str) else set(target)
        bad = [c for c in raw_past if c in targets]
        if bad:
            raise ValueError(f"target columns cannot be past-only covariates: {bad}")
    try:
        cols_all: list[str] = estimator._resolve_covariates(df, target, exclude=raw_past)
    except TypeError:
        cols_all = estimator._resolve_covariates(df, target)
    past_set = set(raw_past)
    cols = [c for c in cols_all if c not in past_set]
    if met_features is not None:
        overlap = [c for c in met_features if c in past_set]
        if overlap:
            raise ValueError(f"covariate(s) cannot be both met_features and past-only: {overlap}")
        met_cols = list(met_features)
    else:
        met_cols = [
            c for c in cols if c not in _CALENDAR_COLS and pd.api.types.is_numeric_dtype(df[c])
        ]
    return cols, met_cols, raw_past


def _resolve_ext_pool(pool: MetPool | pd.DataFrame | None, met_cols: list[str]) -> MetPool | None:
    if pool is None:
        return None
    if isinstance(pool, pd.DataFrame):
        return MetPool.from_frame(pool, met_cols)
    if isinstance(pool, MetPool):
        missing = [c for c in met_cols if c not in pool.df.columns]
        if missing:
            raise KeyError(f"pool columns absent from MetPool: {missing}")
        return (
            MetPool(df=pool.df[met_cols].copy(), met_cols=list(met_cols))
            if list(pool.met_cols) != list(met_cols)
            else pool
        )
    raise TypeError(f"pool must be a MetPool or DataFrame, got {type(pool).__name__}")


def _transform_target_values(arr: np.ndarray, log_transform: bool) -> np.ndarray:
    if not log_transform:
        return arr
    if (arr[np.isfinite(arr)] < 0.0).any():
        raise ValueError("log_transform requires non-negative target values")
    return np.where(np.isfinite(arr), np.log1p(np.maximum(arr, 0.0)), np.nan)


def _iter_anchor_windows(
    df: pd.DataFrame,
    work: np.ndarray,
    design: ICNDesign,
) -> Iterator[tuple[int, int, int, pd.DataFrame, np.ndarray, pd.DataFrame]]:
    n = len(df)
    first = (
        design.context_length
        if design.min_context is None
        else max(1, min(design.min_context, n - 1))
    )
    for s in range(first, max(first, n - design.block_h) + 1, design.stride):
        e = min(s + design.block_h, n)
        if (horizon := e - s) <= 0:
            continue
        past_end = max(s - design.gap_h, 0)
        ctx_start = max(0, past_end - design.context_length)
        yield (
            s,
            e,
            horizon,
            df.iloc[ctx_start:past_end],
            work[..., ctx_start:past_end],
            df.iloc[s:e],
        )


def _apply_past_intervention(
    past: pd.DataFrame,
    pool: MetPool,
    met_cols: list[str],
    design: ICNDesign,
    rng: np.random.Generator,
) -> pd.DataFrame:
    if design.intervene != "past_future":
        return past
    past_cf = past.copy()
    if met_cols:
        past_cf[met_cols] = pool.sample_trajectory(len(past), rng)[met_cols].to_numpy()
    return past_cf


def _draw_pool_futures(
    pool: MetPool, future_index: pd.Index, horizon: int, design: ICNDesign, rng: np.random.Generator
) -> list[pd.DataFrame]:
    return [
        pool.sample_pointwise(horizon, rng)
        if design.pool == "record_pointwise"
        else (
            pool.sample_trajectory(horizon, rng)
            if design.pool == "record_trajectory"
            else pool.sample_climatology(future_index[0], horizon, rng)
        )
        for _ in range(design.n_resamples)
    ]


def _sample_cf_futures(
    hist: np.ndarray,
    past: pd.DataFrame,
    factual_met: pd.DataFrame,
    future_index: pd.Index,
    horizon: int,
    pool: MetPool,
    met_cols: list[str],
    cols: list[str],
    design: ICNDesign,
    rng: np.random.Generator,
    low_support: list[tuple[int, float]],
    anchor_start: int,
) -> list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]] | None:
    """Apply past intervention + A2 gate and sample counterfactual futures."""
    past_cf = _apply_past_intervention(past, pool, met_cols, design, rng)
    if design.support_min_frac > 0 and met_cols:
        support, _ = pool.support_check(factual_met[met_cols])
        if support < design.support_min_frac:
            low_support.append((int(anchor_start), float(support)))
            return None
    if not met_cols:
        return []
    cf_items: list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]] = []
    for fm in _draw_pool_futures(pool, future_index, horizon, design, rng):
        ff = factual_met.copy()
        ff[met_cols] = fm[met_cols].to_numpy()
        cf_items.append((hist, past_cf, ff[cols]))
    return cf_items


def _factual_error_seg(
    obs_seg: np.ndarray, z_obs_seg: np.ndarray, pred_fact: np.ndarray, log_transform: bool
) -> np.ndarray:
    if log_transform:
        err = np.abs(pred_fact - z_obs_seg)
    else:
        fin_obs = obs_seg[np.isfinite(obs_seg)]
        obs_sd = float(np.std(fin_obs)) if fin_obs.size else 1.0
        err = np.abs(pred_fact - obs_seg) / np.maximum(np.maximum(np.abs(obs_seg), obs_sd), 1e-6)
    return np.where(np.isfinite(err), err, 0.0)


def _compute_anchor_paired(
    obs_seg: np.ndarray,
    z_obs_seg: np.ndarray,
    pred_fact: np.ndarray,
    pred_cf: np.ndarray,
    design: ICNDesign,
    has_met: bool,
    *,
    pred_fact_dist_q: np.ndarray | None = None,
    preds_dist_q_cf: np.ndarray | None = None,
    dist_q_arr: np.ndarray | None = None,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(paired_mode, fact_level, cf_levels, cf_level_mean, paired)`` for an anchor.

    ``paired_mode="auto"`` resolves to ``log_ratio`` for a non-negative anchor
    and to ``additive`` otherwise. It never resolves to ``ratio``.

    ``ratio`` divides by the factual forecast, ``y * cf / fact``. That diverges as
    the forecast nears zero: a night-time NO or SO2 hour, or noise around a low
    baseline. ``log_ratio`` applies the same shift in ``log1p`` space, so it is
    additive near zero and multiplicative at scale, with no division.
    """
    if design.paired_mode != "auto":
        pmode = design.paired_mode
    elif design.log_transform:
        pmode = "log_ratio"
    else:
        fin_obs = obs_seg[np.isfinite(obs_seg)]
        pmode = "log_ratio" if (fin_obs.size and float(np.min(fin_obs)) >= 0.0) else "additive"
    fact_level = np.maximum(np.expm1(pred_fact), 0.0) if design.log_transform else pred_fact
    cf_levels = np.maximum(np.expm1(pred_cf), 0.0) if design.log_transform else pred_cf
    cf_level_mean = cf_levels.mean(axis=0)

    if not has_met:
        paired = (
            np.where(np.isfinite(obs_seg), np.maximum(obs_seg, 0.0), np.nan)
            if design.log_transform
            else obs_seg.copy()
        )
    elif pmode == "rank":
        if pred_fact_dist_q is None or preds_dist_q_cf is None or dist_q_arr is None:
            raise ValueError("paired_mode='rank' requires quantile fan outputs")
        if design.log_transform:
            pz = _rank_transport_anchor(
                z_obs_seg, pred_fact_dist_q, preds_dist_q_cf, dist_q_arr, non_negative=False
            )
            paired = np.where(np.isfinite(pz), np.maximum(np.expm1(pz), 0.0), np.nan)
        else:
            fin_o = obs_seg[np.isfinite(obs_seg)]
            paired = _rank_transport_anchor(
                obs_seg,
                pred_fact_dist_q,
                preds_dist_q_cf,
                dist_q_arr,
                non_negative=bool(fin_o.size and np.min(fin_o) >= 0.0),
            )
    elif pmode == "additive":
        paired = obs_seg + (cf_level_mean - fact_level)
    elif pmode == "log_ratio":
        if design.log_transform:
            paired = np.maximum(np.expm1(z_obs_seg + (pred_cf.mean(axis=0) - pred_fact)), 0.0)
        else:
            z_shift = np.log1p(np.maximum(cf_level_mean, 0.0)) - np.log1p(
                np.maximum(fact_level, 0.0)
            )
            paired = np.where(
                np.isfinite(obs_seg),
                np.maximum(np.expm1(np.log1p(np.maximum(obs_seg, 0.0)) + z_shift), 0.0),
                np.nan,
            )
    else:  # "ratio"
        denom = fact_level if design.log_transform else pred_fact
        with np.errstate(divide="ignore", invalid="ignore"):
            paired = obs_seg * np.where(np.abs(denom) > 1e-6, cf_level_mean / denom, np.nan)
    return pmode, fact_level, cf_levels, cf_level_mean, paired


def _record_anchor_draws(
    acc: _DirResult,
    s: int,
    e: int,
    obs_seg: np.ndarray,
    z_obs_seg: np.ndarray,
    pred_fact: np.ndarray,
    pred_cf: np.ndarray,
    preds_q_cf: np.ndarray | None,
    design: ICNDesign,
    has_met: bool,
    quantiles: tuple[float, ...] | None,
    ask_qs: list[float],
    *,
    pred_fact_dist_q: np.ndarray | None = None,
    preds_dist_q_cf: np.ndarray | None = None,
    dist_q_arr: np.ndarray | None = None,
) -> None:
    """Record one anchor's factual/counterfactual level, paired, and quantile draws."""
    pmode, fact_level, cf_levels, cf_level_mean, paired = _compute_anchor_paired(
        obs_seg,
        z_obs_seg,
        pred_fact,
        pred_cf,
        design,
        has_met,
        pred_fact_dist_q=pred_fact_dist_q,
        preds_dist_q_cf=preds_dist_q_cf,
        dist_q_arr=dist_q_arr,
    )
    err_seg = _factual_error_seg(obs_seg, z_obs_seg, pred_fact, design.log_transform)
    for offset, h in enumerate(range(s, e)):
        acc.level_draws.setdefault(h, []).extend((float(v), offset) for v in cf_levels[:, offset])
        acc.paired_draws.setdefault(h, []).append((float(paired[offset]), offset))
        acc.factual_draws.setdefault(h, []).append((float(fact_level[offset]), offset))
        acc.anchor_values.setdefault(h, []).append(float(cf_levels[:, offset].mean()))
        acc.mc_vars.setdefault(h, []).append(float(cf_levels[:, offset].var()))
        acc.factual_errors.setdefault(h, []).append(float(err_seg[offset]))

    if preds_q_cf is not None and quantiles is not None:
        fin_o = obs_seg[np.isfinite(obs_seg)]
        non_neg = bool(fin_o.size and np.min(fin_o) >= 0.0)
        for q in quantiles:
            raw_q = preds_q_cf[:, ask_qs.index(q), :]
            cf_q = np.maximum(np.expm1(raw_q), 0.0) if design.log_transform else raw_q
            if pmode == "additive":
                p_q = obs_seg[None, :] + (cf_q - fact_level[None, :])
            elif pmode == "rank":
                shifted = paired[None, :] + (cf_q - cf_level_mean[None, :])
                p_q = np.maximum(shifted, 0.0) if (design.log_transform or non_neg) else shifted
            elif design.log_transform:
                p_q = np.maximum(np.expm1(z_obs_seg[None, :] + (raw_q - pred_fact[None, :])), 0.0)
            elif pmode == "log_ratio":
                z_s = np.log1p(np.maximum(cf_q, 0.0)) - np.log1p(
                    np.maximum(fact_level[None, :], 0.0)
                )
                p_q = np.maximum(np.expm1(np.log1p(np.maximum(obs_seg[None, :], 0.0)) + z_s), 0.0)
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    p_q = np.where(
                        (pred_fact[None, :] > 1e-6) & (obs_seg[None, :] >= 0.0),
                        obs_seg[None, :] * (cf_q / pred_fact[None, :]),
                        np.nan,
                    )
            qd, pqd = acc.quantile_draws[q], acc.paired_quantile_draws[q]
            for offset, h in enumerate(range(s, e)):
                qd.setdefault(h, []).extend((float(v), offset) for v in cf_q[:, offset])
                pqd.setdefault(h, []).extend((float(v), offset) for v in p_q[:, offset])

    for h in range(s, e):
        acc.anchor_count[h] = acc.anchor_count.get(h, 0) + 1


def _run_univariate_batch(
    pipeline: ICLPipeline,
    flat_items: Sequence[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]],
    cols: list[str],
    target: str,
    qplan: _QuantilePlan,
    point_estimate: str = "median",
) -> tuple[np.ndarray, np.ndarray | None]:
    if qplan.ask_qs:
        q_pipe: Any = pipeline
        preds_q = np.asarray(
            q_pipe.forecast_quantiles_batch(flat_items, cols, target, qplan.ask_qs), dtype=float
        )
        preds_med = (
            _trapezoidal_quantile_mean(preds_q[:, qplan.dist_idx, :], qplan.dist_q_arr)
            if (point_estimate == "quantile_mean" and qplan.dist_idx)
            else preds_q[:, qplan.i50_ask, :]
        )
        return preds_med, preds_q
    if hasattr(pipeline, "forecast_batch"):
        b_pipe: Any = pipeline
        return np.asarray(b_pipe.forecast_batch(flat_items, cols, target), dtype=float), None
    return np.stack(
        [
            np.asarray(pipeline.forecast(h_i, p_i, f_i, cols, target), dtype=float)
            for h_i, p_i, f_i in flat_items
        ]
    ), None


def _batch_limit_for(pipeline: Any, min_items: int, can_batch: bool) -> int:
    if not can_batch:
        return 1
    est_bs = getattr(getattr(pipeline, "estimator", None), "batch_size", None)
    return max(int(est_bs) if est_bs is not None else 32, min_items)


def _unpack_anchor_preds(
    preds_med: np.ndarray,
    preds_q: np.ndarray | None,
    cursor: int,
    n_cf: int,
    has_met: bool,
    n_resamples: int,
    qplan: _QuantilePlan,
    var_idx: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    pred_fact = preds_med[cursor] if var_idx is None else preds_med[cursor, var_idx]
    fact_q_row = (
        None
        if preds_q is None
        else (preds_q[cursor] if var_idx is None else preds_q[cursor, var_idx])
    )
    if has_met:
        pred_cf = (
            preds_med[cursor + 1 : cursor + 1 + n_cf]
            if var_idx is None
            else preds_med[cursor + 1 : cursor + 1 + n_cf, var_idx]
        )
        preds_q_cf = (
            None
            if preds_q is None
            else (
                preds_q[cursor + 1 : cursor + 1 + n_cf]
                if var_idx is None
                else preds_q[cursor + 1 : cursor + 1 + n_cf, var_idx]
            )
        )
    else:
        pred_cf = np.repeat(pred_fact[None, :], n_resamples, axis=0)
        preds_q_cf = (
            np.repeat(fact_q_row[None, :, :], n_resamples, axis=0)
            if fact_q_row is not None
            else None
        )
    fact_dq = fact_q_row[qplan.dist_idx, :] if (fact_q_row is not None and qplan.dist_idx) else None
    cf_dq = (
        preds_q_cf[:, qplan.dist_idx, :] if (preds_q_cf is not None and qplan.dist_idx) else None
    )
    return pred_fact, pred_cf, preds_q_cf, fact_dq, cf_dq


def _one_direction(
    df: pd.DataFrame,
    target: str,
    design: ICNDesign,
    pipeline: ICLPipeline,
    met_cols: list[str],
    cols: list[str],
    external_pool: MetPool | None = None,
    quantiles: tuple[float, ...] | None = None,
) -> _DirResult:
    """Run ICN in one orientation; return draws, counts, spreads and flags."""
    rng = np.random.default_rng(design.seed)
    observed = df[target].to_numpy(dtype=float)
    work_target = _transform_target_values(observed.copy(), design.log_transform)
    pool = external_pool if external_pool is not None else MetPool(df[met_cols], met_cols)
    acc, has_met = _empty_dir_result(quantiles), bool(met_cols)
    qplan = _resolve_quantile_plan("chronos", quantiles, pipeline, design)
    can_batch = bool(qplan.ask_qs) or hasattr(pipeline, "forecast_batch")
    batch_limit = _batch_limit_for(
        pipeline, 1 + (max(1, design.n_resamples) if has_met else 0), can_batch
    )
    pending: list[_PendingAnchor] = []
    pending_items, pending_horizon = 0, None

    def _flush() -> None:
        nonlocal pending, pending_items, pending_horizon
        if not pending:
            return
        flat_items = [item for entry in pending for item in (entry.factual_item, *entry.cf_items)]
        preds_med, preds_q = _run_univariate_batch(
            pipeline, flat_items, cols, target, qplan, point_estimate=design.point_estimate
        )
        cursor = 0
        for entry in pending:
            n_cf = len(entry.cf_items)
            pred_fact, pred_cf, preds_q_cf, fact_dq, cf_dq = _unpack_anchor_preds(
                preds_med, preds_q, cursor, n_cf, has_met, design.n_resamples, qplan
            )
            _record_anchor_draws(
                acc,
                entry.start,
                entry.end,
                observed[entry.start : entry.end],
                work_target[entry.start : entry.end],
                pred_fact,
                pred_cf,
                preds_q_cf,
                design,
                has_met,
                quantiles,
                qplan.ask_qs,
                pred_fact_dist_q=fact_dq,
                preds_dist_q_cf=cf_dq,
                dist_q_arr=qplan.dist_q_arr if qplan.dist_idx else None,
            )
            cursor += 1 + n_cf
        pending, pending_items, pending_horizon = [], 0, None

    for s, e, horizon, past, hist, factual_met in _iter_anchor_windows(df, work_target, design):
        cf_items = _sample_cf_futures(
            hist,
            past,
            factual_met,
            df.index[s:e],
            horizon,
            pool,
            met_cols,
            cols,
            design,
            rng,
            acc.low_support,
            s,
        )
        if cf_items is None:
            continue
        entry = _PendingAnchor(s, e, (hist, past, factual_met[cols]), cf_items)
        entry_items = 1 + len(cf_items)
        if pending and (pending_horizon != horizon or pending_items + entry_items > batch_limit):
            _flush()
        pending.append(entry)
        pending_items += entry_items
        pending_horizon = horizon
        if not can_batch:
            _flush()
    _flush()
    return acc


def build_icn_draw_bank(
    estimator: Any,
    df: pd.DataFrame,
    target: str,
    design: ICNDesign | None = None,
    pipeline: ICLPipeline | None = None,
    met_features: list[str] | None = None,
    schema: str = "chronos",
    pool: MetPool | pd.DataFrame | None = None,
    quantiles: Sequence[float] | None = None,
    past_only_covariates: Sequence[str] | None = None,
) -> ICNDrawBank:
    """Run ICN forward/reverse model passes once and return a reusable :class:`ICNDrawBank`."""
    design = design or ICNDesign()
    if hasattr(estimator, "_check_index"):
        estimator._check_index(df.index)
    cols, met_cols, past_only_cols = _resolve_met_cols(
        estimator, df, target, met_features, past_only_covariates=past_only_covariates
    )
    pipe = (
        pipeline
        if pipeline is not None
        else ChronosICLPipeline(estimator, past_only_cols=past_only_cols)
    )
    req_qs = _resolve_quantile_plan(schema, quantiles, pipe, design).req_qs
    ext_pool = _resolve_ext_pool(pool, met_cols)
    fwd_res, rev_res = _run_directions(
        design.direction,
        df,
        ext_pool,
        _reverse_frame,
        lambda f, p: _one_direction(
            f, target, design, pipe, met_cols, cols, external_pool=p, quantiles=req_qs
        ),
    )
    return ICNDrawBank(
        index=pd.DatetimeIndex(df.index),
        observed=df[target].to_numpy(dtype=float),
        target=target,
        design=design,
        forward=fwd_res,
        reverse=rev_res,
        quantiles=req_qs,
        external_pool=ext_pool is not None,
        schema=schema,
        past_only_cols=tuple(past_only_cols),
    )


def normalise_in_context(
    estimator: Any,
    df: pd.DataFrame,
    target: str,
    design: ICNDesign | None = None,
    pipeline: ICLPipeline | None = None,
    met_features: list[str] | None = None,
    schema: str = "chronos",
    pool: MetPool | pd.DataFrame | None = None,
    quantiles: Sequence[float] | None = None,
    past_only_covariates: Sequence[str] | None = None,
) -> ICNResult:
    """In-context meteorological normalisation of ``target`` in ``df``."""
    return build_icn_draw_bank(
        estimator,
        df,
        target,
        design=design,
        pipeline=pipeline,
        met_features=met_features,
        schema=schema,
        pool=pool,
        quantiles=quantiles,
        past_only_covariates=past_only_covariates,
    ).aggregate()


def _one_direction_multivariate(
    df: pd.DataFrame,
    targets: list[str],
    design: ICNDesign,
    pipeline: MultivariateICLPipeline,
    met_cols: list[str],
    cols: list[str],
    external_pool: MetPool | None = None,
    quantiles: tuple[float, ...] | None = None,
) -> dict[str, _DirResult]:
    """Run joint multivariate ICN in one orientation sharing counterfactual weather draws."""
    n_var, rng = len(targets), np.random.default_rng(design.seed)
    obs_mat = np.stack([df[t].to_numpy(dtype=float) for t in targets], axis=0)
    work_mat = np.stack(
        [_transform_target_values(obs_mat[i], design.log_transform) for i in range(n_var)], axis=0
    )
    pool = external_pool if external_pool is not None else MetPool(df[met_cols], met_cols)
    accs = {t: _empty_dir_result(quantiles) for t in targets}
    low_support: list[tuple[int, float]] = []
    has_met = bool(met_cols)
    batch_limit = _batch_limit_for(
        pipeline, 1 + (max(1, design.n_resamples) if has_met else 0), True
    )
    qplan = _resolve_quantile_plan("chronos", quantiles, pipeline, design, multivariate=True)
    pending: list[_PendingAnchor] = []
    pending_items, pending_horizon = 0, None

    def _flush() -> None:
        nonlocal pending, pending_items, pending_horizon
        if not pending:
            return
        flat_items = [item for entry in pending for item in (entry.factual_item, *entry.cf_items)]
        preds_q: np.ndarray | None = None
        if qplan.ask_qs:
            preds_q = np.asarray(
                pipeline.forecast_multivariate_batch(flat_items, cols, targets, qplan.ask_qs),
                dtype=float,
            )
            preds_med = (
                _trapezoidal_quantile_mean(preds_q[:, :, qplan.dist_idx, :], qplan.dist_q_arr)
                if (design.point_estimate == "quantile_mean" and qplan.dist_idx)
                else preds_q[:, :, qplan.i50_ask, :]
            )
        else:
            preds_med = np.asarray(
                pipeline.forecast_multivariate_batch(flat_items, cols, targets, None), dtype=float
            )
        cursor = 0
        for entry in pending:
            n_cf = len(entry.cf_items)
            for vi, tgt in enumerate(targets):
                pred_fact, pred_cf, preds_q_cf, fact_dq, cf_dq = _unpack_anchor_preds(
                    preds_med, preds_q, cursor, n_cf, has_met, design.n_resamples, qplan, var_idx=vi
                )
                _record_anchor_draws(
                    accs[tgt],
                    entry.start,
                    entry.end,
                    obs_mat[vi, entry.start : entry.end],
                    work_mat[vi, entry.start : entry.end],
                    pred_fact,
                    pred_cf,
                    preds_q_cf,
                    design,
                    has_met,
                    quantiles,
                    qplan.ask_qs,
                    pred_fact_dist_q=fact_dq,
                    preds_dist_q_cf=cf_dq,
                    dist_q_arr=qplan.dist_q_arr if qplan.dist_idx else None,
                )
            cursor += 1 + n_cf
        pending, pending_items, pending_horizon = [], 0, None

    for s, e, horizon, past, hist, factual_met in _iter_anchor_windows(df, work_mat, design):
        cf_items = _sample_cf_futures(
            hist,
            past,
            factual_met,
            df.index[s:e],
            horizon,
            pool,
            met_cols,
            cols,
            design,
            rng,
            low_support,
            s,
        )
        if cf_items is None:
            continue
        entry = _PendingAnchor(s, e, (hist, past, factual_met[cols]), cf_items)
        entry_items = 1 + len(cf_items)
        if pending and (pending_horizon != horizon or pending_items + entry_items > batch_limit):
            _flush()
        pending.append(entry)
        pending_items += entry_items
        pending_horizon = horizon
    _flush()
    for tgt in targets:
        accs[tgt].low_support.extend(low_support)
    return accs


def normalise_in_context_multivariate(
    estimator: Any,
    df: pd.DataFrame,
    targets: Sequence[str],
    design: ICNDesign | None = None,
    pipeline: MultivariateICLPipeline | None = None,
    met_features: list[str] | None = None,
    schema: str = "chronos",
    pool: MetPool | pd.DataFrame | None = None,
    quantiles: Sequence[float] | None = None,
    past_only_covariates: Sequence[str] | None = None,
) -> dict[str, ICNResult]:
    """Joint multivariate ICN over co-varying pollutants sharing weather draws."""
    target_list = list(dict.fromkeys(str(t) for t in targets))
    if not target_list:
        raise ValueError("targets must contain at least one target column")
    missing = [t for t in target_list if t not in df.columns]
    if missing:
        raise KeyError(f"target columns absent from frame: {missing}")
    design = design or ICNDesign()
    if hasattr(estimator, "_check_index"):
        estimator._check_index(df.index)
    cols, met_cols, past_only_cols = _resolve_met_cols(
        estimator, df, target_list, met_features, past_only_covariates=past_only_covariates
    )
    pipe: MultivariateICLPipeline = (
        pipeline
        if pipeline is not None
        else ChronosMultivariateICLPipeline(estimator, past_only_cols=past_only_cols)
    )
    if not hasattr(pipe, "forecast_multivariate_batch"):
        raise TypeError(
            f"pipeline {type(pipe).__name__} does not implement forecast_multivariate_batch"
        )
    req_qs = _resolve_quantile_plan(schema, quantiles, pipe, design, multivariate=True).req_qs
    ext_pool = _resolve_ext_pool(pool, met_cols)
    fwd_map, rev_map = _run_directions(
        design.direction,
        df,
        ext_pool,
        _reverse_frame,
        lambda f, p: _one_direction_multivariate(
            f, target_list, design, pipe, met_cols, cols, external_pool=p, quantiles=req_qs
        ),
    )
    idx = pd.DatetimeIndex(df.index)
    return {
        tgt: ICNDrawBank(
            index=idx,
            observed=df[tgt].to_numpy(dtype=float),
            target=tgt,
            design=design,
            forward=fwd_map[tgt] if fwd_map is not None else None,
            reverse=rev_map[tgt] if rev_map is not None else None,
            quantiles=req_qs,
            external_pool=ext_pool is not None,
            schema=schema,
            past_only_cols=tuple(past_only_cols),
        ).aggregate()
        for tgt in target_list
    }


def _one_direction_multisite(
    site_frames: dict[str, pd.DataFrame],
    target: str,
    design: ICNDesign,
    pipeline: ICLPipeline,
    met_cols: list[str],
    cols: list[str],
    external_pool: MetPool | None,
    quantiles: tuple[float, ...] | None,
) -> dict[str, _DirResult]:
    """Execute one orientation across sites, batching co-occurring anchors per slot."""
    accs, has_met = {st: _empty_dir_result(quantiles) for st in site_frames}, bool(met_cols)
    qplan = _resolve_quantile_plan("chronos", quantiles, pipeline, design)
    grouped: dict[tuple[pd.Timestamp, int], list[_PreparedSiteAnchor]] = {}
    for st, df_st in site_frames.items():
        rng = np.random.default_rng(design.seed)
        obs_arr = df_st[target].to_numpy(dtype=float)
        work_arr = _transform_target_values(obs_arr, design.log_transform)
        pool = external_pool if external_pool is not None else MetPool(df_st[met_cols], met_cols)
        for s, e, horizon, past, hist, factual_met in _iter_anchor_windows(df_st, work_arr, design):
            cf_items = _sample_cf_futures(
                hist,
                past,
                factual_met,
                df_st.index[s:e],
                horizon,
                pool,
                met_cols,
                cols,
                design,
                rng,
                accs[st].low_support,
                s,
            )
            if cf_items is not None:
                grouped.setdefault((pd.Timestamp(df_st.index[s]), horizon), []).append(
                    _PreparedSiteAnchor(
                        st,
                        s,
                        e,
                        obs_arr[s:e],
                        work_arr[s:e],
                        (hist, past, factual_met[cols]),
                        cf_items,
                    )
                )
    for group in grouped.values():
        fact_med, fact_q = _run_univariate_batch(
            pipeline,
            [g.factual_item for g in group],
            cols,
            target,
            qplan,
            point_estimate=design.point_estimate,
        )
        cf_med_by_k: list[np.ndarray] = []
        cf_q_by_k: list[np.ndarray] = []
        if has_met:
            for k in range(design.n_resamples):
                k_med, k_q = _run_univariate_batch(
                    pipeline,
                    [g.cf_items[k] for g in group],
                    cols,
                    target,
                    qplan,
                    point_estimate=design.point_estimate,
                )
                cf_med_by_k.append(k_med)
                if k_q is not None:
                    cf_q_by_k.append(k_q)
        for gi, g in enumerate(group):
            pred_fact = fact_med[gi]
            if has_met:
                pred_cf = np.stack([m[gi] for m in cf_med_by_k], axis=0)
                preds_q_cf = (
                    np.stack([qa[gi] for qa in cf_q_by_k], axis=0) if fact_q is not None else None
                )
            else:
                pred_cf = np.repeat(pred_fact[None, :], design.n_resamples, axis=0)
                preds_q_cf = (
                    np.repeat(fact_q[gi][None, :, :], design.n_resamples, axis=0)
                    if fact_q is not None
                    else None
                )
            _record_anchor_draws(
                accs[g.site],
                g.start,
                g.end,
                g.obs_seg,
                g.z_obs_seg,
                pred_fact,
                pred_cf,
                preds_q_cf,
                design,
                has_met,
                quantiles,
                qplan.ask_qs,
                pred_fact_dist_q=fact_q[gi, qplan.dist_idx, :]
                if (fact_q is not None and qplan.dist_idx)
                else None,
                preds_dist_q_cf=preds_q_cf[:, qplan.dist_idx, :]
                if (preds_q_cf is not None and qplan.dist_idx)
                else None,
                dist_q_arr=qplan.dist_q_arr if qplan.dist_idx else None,
            )
    return accs


def normalise_in_context_multisite(
    estimator: Any,
    frames: Mapping[str, pd.DataFrame],
    target: str,
    design: ICNDesign | None = None,
    pipeline: ICLPipeline | None = None,
    met_features: list[str] | None = None,
    schema: str = "chronos",
    pool: MetPool | pd.DataFrame | None = None,
    quantiles: Sequence[float] | None = None,
    cross_learning: bool = True,
    past_only_covariates: Sequence[str] | None = None,
) -> dict[str, ICNResult]:
    """Run ICN across a station network, optionally sharing cross-site context per slot."""
    if not frames:
        raise ValueError("frames is empty; nothing to normalise")
    names = [str(k) for k in frames]
    site_frames = {str(k): v for k, v in frames.items()}
    design = design or ICNDesign()
    first = site_frames[names[0]]
    if target not in first.columns:
        raise KeyError(f"site {names[0]!r} has no column {target!r}")
    if hasattr(estimator, "_check_index"):
        estimator._check_index(first.index)
    cols, met_cols, past_only_cols = _resolve_met_cols(
        estimator, first, target, met_features, past_only_covariates=past_only_covariates
    )
    need_cols = list(dict.fromkeys([target, *cols, *met_cols, *past_only_cols]))
    for name in names:
        df_st = site_frames[name]
        if target not in df_st.columns:
            raise KeyError(f"site {name!r} has no column {target!r}")
        if hasattr(estimator, "_check_index"):
            estimator._check_index(df_st.index)
        missing = [c for c in need_cols if c not in df_st.columns]
        if missing:
            raise KeyError(f"site {name!r} is missing columns {missing}")
    if not cross_learning:
        return {
            name: normalise_in_context(
                estimator,
                site_frames[name],
                target,
                design=design,
                pipeline=pipeline,
                met_features=met_cols,
                schema=schema,
                pool=pool,
                quantiles=quantiles,
                past_only_covariates=past_only_cols,
            )
            for name in names
        }
    pipe = (
        pipeline
        if pipeline is not None
        else ChronosICLPipeline(estimator, cross_learning=True, past_only_cols=past_only_cols)
    )
    req_qs = _resolve_quantile_plan(schema, quantiles, pipe, design).req_qs
    ext_pool = _resolve_ext_pool(pool, met_cols)
    fwd_map, rev_map = _run_directions(
        design.direction,
        site_frames,
        ext_pool,
        lambda fm: {k: _reverse_frame(v) for k, v in fm.items()},
        lambda fm, p: _one_direction_multisite(fm, target, design, pipe, met_cols, cols, p, req_qs),
    )
    return {
        name: ICNDrawBank(
            index=pd.DatetimeIndex(site_frames[name].index),
            observed=site_frames[name][target].to_numpy(dtype=float),
            target=target,
            design=design,
            forward=fwd_map[name] if fwd_map is not None else None,
            reverse=rev_map[name] if rev_map is not None else None,
            quantiles=req_qs,
            external_pool=ext_pool is not None,
            schema=schema,
            past_only_cols=tuple(past_only_cols),
        ).aggregate()
        for name in names
    }


def _anchor_spread(anchor_values: dict[int, list[float]], n: int) -> np.ndarray:
    """Per-hour across-anchor standard deviation."""
    out = np.full(n, np.nan)
    for h, vals in anchor_values.items():
        if len(vals) >= 2:
            out[h] = float(np.nanstd(vals))
    return out


def _eval_icn_coalitions_dir(
    df: pd.DataFrame,
    target: str,
    design: ICNDesign,
    pipeline: ICLPipeline,
    players: list[tuple[str, list[str]]],
    coalitions: Sequence[frozenset[int]],
    met_cols: list[str],
    cols: list[str],
    estimate: str,
    external_pool: MetPool | None = None,
) -> dict[frozenset[int], tuple[dict[int, list[tuple[float, int]]], dict[int, list[float]]]]:
    """Evaluate all requested Shapley/sequential coalitions in one direction sharing CRN weather."""
    all_fixed, rng = frozenset(range(len(players))), np.random.default_rng(design.seed)
    obs_arr = df[target].to_numpy(dtype=float)
    work_target = _transform_target_values(obs_arr, design.log_transform)
    pool = external_pool if external_pool is not None else MetPool(df[met_cols], met_cols)
    draws_by_c: dict[frozenset[int], dict[int, list[tuple[float, int]]]] = {
        c: {} for c in coalitions
    }
    errs_by_c: dict[frozenset[int], dict[int, list[float]]] = {c: {} for c in coalitions}
    coal_res_cols = [
        (c, [f for i, (_, feats) in enumerate(players) if i not in c for f in feats])
        for c in coalitions
        if c != all_fixed
    ]
    has_met = bool(met_cols)
    qplan = _resolve_quantile_plan("chronos", None, pipeline, design)
    can_batch = bool(qplan.ask_qs) or hasattr(pipeline, "forecast_batch")
    batch_limit = _batch_limit_for(
        pipeline, 1 + len(coal_res_cols) * (design.n_resamples if met_cols else 0), can_batch
    )
    pending: list[
        tuple[
            int,
            int,
            tuple[np.ndarray, pd.DataFrame, pd.DataFrame],
            list[tuple[frozenset[int], list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]]]],
        ]
    ] = []
    pending_items, pending_horizon = 0, None

    def _flush() -> None:
        nonlocal pending, pending_items, pending_horizon
        if not pending:
            return
        flat_items = [
            item
            for _, _, fi, cbs in pending
            for item in (fi, *(ci for _, cis in cbs for ci in cis))
        ]
        preds_med, preds_q = _run_univariate_batch(
            pipeline, flat_items, cols, target, qplan, point_estimate=design.point_estimate
        )
        cursor = 0
        for s, e, _, coal_blocks in pending:
            fact_cursor, pred_fact = cursor, preds_med[cursor]
            fact_dq = (
                preds_q[cursor, qplan.dist_idx, :]
                if (preds_q is not None and qplan.dist_idx)
                else None
            )
            cursor += 1
            obs_seg, z_obs_seg = obs_arr[s:e], work_target[s:e]
            err_seg = _factual_error_seg(obs_seg, z_obs_seg, pred_fact, design.log_transform)
            fact_level = np.maximum(np.expm1(pred_fact), 0.0) if design.log_transform else pred_fact
            if all_fixed in draws_by_c:
                vals_f = (
                    np.where(np.isfinite(obs_seg), np.maximum(obs_seg, 0.0), np.nan)
                    if (estimate == "paired" and design.log_transform)
                    else (obs_seg.copy() if estimate == "paired" else fact_level)
                )
                for offset, h in enumerate(range(s, e)):
                    draws_by_c[all_fixed].setdefault(h, []).append((float(vals_f[offset]), offset))
                    errs_by_c[all_fixed].setdefault(h, []).append(float(err_seg[offset]))
            for c, c_items in coal_blocks:
                n_cf = len(c_items)
                if n_cf > 0:
                    pred_cf = preds_med[cursor : cursor + n_cf]
                    preds_q_cf = preds_q[cursor : cursor + n_cf] if preds_q is not None else None
                    cursor += n_cf
                else:
                    pred_cf = np.repeat(pred_fact[None, :], design.n_resamples, axis=0)
                    preds_q_cf = (
                        np.repeat(preds_q[fact_cursor][None, :, :], design.n_resamples, axis=0)
                        if preds_q is not None
                        else None
                    )
                _, _, cf_levels, _, paired = _compute_anchor_paired(
                    obs_seg,
                    z_obs_seg,
                    pred_fact,
                    pred_cf,
                    design,
                    has_met,
                    pred_fact_dist_q=fact_dq,
                    preds_dist_q_cf=preds_q_cf[:, qplan.dist_idx, :]
                    if (preds_q_cf is not None and qplan.dist_idx)
                    else None,
                    dist_q_arr=qplan.dist_q_arr if qplan.dist_idx else None,
                )
                for offset, h in enumerate(range(s, e)):
                    if estimate == "paired":
                        draws_by_c[c].setdefault(h, []).append((float(paired[offset]), offset))
                    else:
                        draws_by_c[c].setdefault(h, []).extend(
                            (float(v), offset) for v in cf_levels[:, offset]
                        )
                    errs_by_c[c].setdefault(h, []).append(float(err_seg[offset]))
        pending, pending_items, pending_horizon = [], 0, None

    for s, e, horizon, past, hist, factual_met in _iter_anchor_windows(df, work_target, design):
        if (
            design.support_min_frac > 0
            and met_cols
            and pool.support_check(factual_met[met_cols])[0] < design.support_min_frac
        ):
            continue
        past_cf = _apply_past_intervention(past, pool, met_cols, design, rng)
        cf_future_mets = (
            _draw_pool_futures(pool, df.index[s:e], horizon, design, rng) if met_cols else []
        )
        coal_blocks, entry_items = [], 1
        for c, res_c in coal_res_cols:
            if not met_cols or not res_c:
                c_items = (
                    [(hist, past_cf, factual_met[cols])] * design.n_resamples if met_cols else []
                )
            else:
                c_items = []
                for fm in cf_future_mets:
                    ff = factual_met.copy()
                    ff[res_c] = fm[res_c].to_numpy()
                    c_items.append((hist, past_cf, ff[cols]))
            coal_blocks.append((c, c_items))
            entry_items += len(c_items)
        if pending and (pending_horizon != horizon or pending_items + entry_items > batch_limit):
            _flush()
        pending.append((s, e, (hist, past, factual_met[cols]), coal_blocks))
        pending_items += entry_items
        pending_horizon = horizon
        if not can_batch:
            _flush()
    _flush()
    return {c: (draws_by_c[c], errs_by_c[c]) for c in coalitions}


def _term_summary_row(term: str, kind: str, arr: np.ndarray) -> tuple[float, float, dict[str, Any]]:
    fin = arr[np.isfinite(arr)]
    m_val = float(np.mean(fin)) if fin.size else float("nan")
    s_val = float(np.std(fin)) if fin.size else float("nan")
    return (
        m_val,
        s_val,
        {
            "term": term,
            "kind": kind,
            "mean": m_val,
            "std": s_val,
            "mean_abs": float(np.mean(np.abs(fin))) if fin.size else float("nan"),
            "max_abs": float(np.max(np.abs(fin))) if fin.size else 0.0,
        },
    )


def icn_decompose(
    estimator: Any,
    df: pd.DataFrame,
    target: str = "value",
    *,
    design: ICNDesign | None = None,
    pipeline: ICLPipeline | None = None,
    met_features: list[str] | None = None,
    groups: Mapping[str, Sequence[str]] | None = None,
    attribution: str | None = None,
    n_permutations: int | None = None,
    estimate: str = "level",
    pool: MetPool | pd.DataFrame | None = None,
    include_diagnostics: bool = False,
    return_interactions: bool = False,
    past_only_covariates: Sequence[str] | None = None,
) -> Any:
    """In-context meteorological attribution and Shapley decomposition for Chronos."""
    from math import factorial

    from ..analysis.decomposition import (
        _MET_RESULT_COLUMNS,
        ShapleyInteractionResult,
        _compute_interaction_indices,
        _met_result,
        _players_from_groups,
    )
    from .estimator import to_indexed_frame

    if estimate not in ("level", "paired"):
        raise ValueError(f"estimate must be 'level' or 'paired', got {estimate!r}")
    method = (
        attribution
        if attribution is not None
        else ("shapley" if (groups is not None or return_interactions) else "sequential")
    )
    if method not in ("sequential", "shapley"):
        raise ValueError(f"attribution must be 'sequential' or 'shapley', got {attribution!r}")
    if return_interactions and (method != "shapley" or n_permutations is not None):
        raise ValueError("`return_interactions=True` requires exact Shapley (n_permutations=None).")

    work = df.copy() if isinstance(df.index, pd.DatetimeIndex) else to_indexed_frame(df.copy())
    if target not in work.columns:
        raise KeyError(f"target {target!r} absent from df")
    design = design or ICNDesign.v1()
    if hasattr(estimator, "_check_index"):
        estimator._check_index(work.index)
    cols, met_cols, past_only_cols = _resolve_met_cols(
        estimator, work, target, met_features, past_only_covariates=past_only_covariates
    )
    if not met_cols:
        raise ValueError("icn_decompose requires at least one meteorological feature.")

    if groups is not None:
        players = _players_from_groups(groups, met_cols)
    else:
        reserved = [f for f in met_cols if f in _MET_RESULT_COLUMNS]
        if reserved:
            raise ValueError(
                f"meteorological feature(s) {reserved} clash with result column names; pass `groups` to give them different player names."
            )
        players = [(f, [f]) for f in met_cols]
    k_players = len(players)
    if method == "shapley" and n_permutations is None and k_players > 10:
        raise ValueError(
            f"exact Shapley over {k_players} features needs 2**{k_players} coalitions; pass `groups` or `n_permutations`."
        )

    all_fixed, none_fixed = frozenset(range(k_players)), frozenset[int]()
    orders_sampled: list[list[int]] = []
    if method == "sequential":
        needed = {frozenset(range(i)) for i in range(k_players + 1)}
    elif n_permutations is None:
        needed = {
            frozenset(i for i in range(k_players) if mask >> i & 1)
            for mask in range(1 << k_players)
        }
    else:
        rng_perm = np.random.default_rng(design.seed)
        needed = {none_fixed, all_fixed}
        for _ in range((int(n_permutations) + 1) // 2):
            perm = [int(i) for i in rng_perm.permutation(k_players)]
            for order in (perm, perm[::-1]):
                orders_sampled.append(order)
                cur = none_fixed
                for i in order:
                    cur = cur | {i}
                    needed.add(cur)

    coalitions = sorted(needed, key=lambda s: (len(s), sorted(s)))
    pipe = (
        pipeline
        if pipeline is not None
        else ChronosICLPipeline(estimator, past_only_cols=past_only_cols)
    )
    ext_pool = _resolve_ext_pool(pool, met_cols)
    n = len(work)
    fwd_map, rev_map = _run_directions(
        design.direction,
        work,
        ext_pool,
        _reverse_frame,
        lambda f, p: _eval_icn_coalitions_dir(
            f, target, design, pipe, players, coalitions, met_cols, cols, estimate, p
        ),
    )

    coal_series: dict[frozenset[int], np.ndarray] = {}
    for c in coalitions:
        arr = np.full(n, np.nan, dtype=float)
        for h in range(n):
            draws_h: list[tuple[float, int]] = []
            errs_h: list[float] = []
            if fwd_map is not None:
                draws_h.extend(fwd_map[c][0].get(h, ()))
                errs_h.extend(fwd_map[c][1].get(h, ()))
            if rev_map is not None:
                draws_h.extend(rev_map[c][0].get(n - 1 - h, ()))
                errs_h.extend(rev_map[c][1].get(n - 1 - h, ()))
            if draws_h:
                arr[h] = _aggregate(
                    draws_h,
                    design.aggregate,
                    design.lead_tau,
                    surprise_errors=errs_h,
                    surprise_tau=design.surprise_tau,
                )
        coal_series[c] = arr

    contribs: dict[str, np.ndarray] = {name: np.zeros(n, dtype=float) for name, _ in players}
    if method == "sequential":
        prev = none_fixed
        for idx, (name, _) in enumerate(players):
            cur_s = prev | {idx}
            contribs[name], prev = coal_series[cur_s] - coal_series[prev], cur_s
    elif n_permutations is None:
        wt = [
            factorial(s) * factorial(k_players - s - 1) / factorial(k_players)
            for s in range(k_players)
        ]
        for s_set in coalitions:
            for idx, (name, _) in enumerate(players):
                if idx not in s_set:
                    contribs[name] += wt[len(s_set)] * (
                        coal_series[s_set | {idx}] - coal_series[s_set]
                    )
    else:
        for order in orders_sampled:
            prev = none_fixed
            for idx in order:
                cur_s = prev | {idx}
                contribs[players[idx][0]] += coal_series[cur_s] - coal_series[prev]
                prev = cur_s
        for name, _ in players:
            contribs[name] /= float(len(orders_sampled))

    res_df = pd.DataFrame(
        {"observed": work[target].to_numpy(dtype=float)},
        index=pd.DatetimeIndex(work.index, name="date"),
    )
    frame = _met_result(
        res_df,
        coal_series[none_fixed],
        contribs,
        include_diagnostics=bool(include_diagnostics or return_interactions),
    )
    if not return_interactions:
        return frame

    pnames = [p[0] for p in players]
    main_dict, pair_dict = _compute_interaction_indices(pnames, coal_series, contribs)
    main_df, pair_df = (
        pd.DataFrame(main_dict, index=frame.index),
        pd.DataFrame(pair_dict, index=frame.index),
    )
    mean_mat = pd.DataFrame(np.zeros((k_players, k_players)), index=pnames, columns=pnames)
    std_mat = pd.DataFrame(np.zeros((k_players, k_players)), index=pnames, columns=pnames)
    summary_rows: list[dict[str, Any]] = []
    for i, name in enumerate(pnames):
        mv, sv, row = _term_summary_row(name, "main", main_df[name].to_numpy(dtype=float))
        mean_mat.iloc[i, i], std_mat.iloc[i, i] = mv, sv
        summary_rows.append(row)
        for j in range(i + 1, k_players):
            pn = f"{name}:{pnames[j]}"
            mv, sv, row = _term_summary_row(pn, "interaction", pair_df[pn].to_numpy(dtype=float))
            mean_mat.iloc[i, j] = mean_mat.iloc[j, i] = mv
            std_mat.iloc[i, j] = std_mat.iloc[j, i] = sv
            summary_rows.append(row)
    summary_df = pd.DataFrame(
        summary_rows, columns=["term", "kind", "mean", "std", "mean_abs", "max_abs"]
    )
    if not summary_df.empty:
        summary_df = summary_df.sort_values(
            ["std", "mean_abs"], ascending=[False, False]
        ).reset_index(drop=True)
    return ShapleyInteractionResult(
        decomposition=frame,
        main_effects=main_df,
        pairwise=pair_df,
        mean_matrix=mean_mat,
        std_matrix=std_mat,
        summary=summary_df,
    )


def _rc_score(r: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return 0.0
    if (e0 := float(np.mean(r[mask] ** 2))) <= 1e-12:
        return 0.0
    return float(max(0.0, (e0 - float(np.mean((r[mask] - pred[mask]) ** 2))) / max(e0, 1e-12)))


def _named_series(series: pd.Series, name: Any) -> pd.Series:
    series.name = name
    return series


def debias_icn_residuals(
    result: ICNResult,
    df_met: pd.DataFrame,
    *,
    met_cols: Sequence[str] | None = None,
    pool: MetPool | pd.DataFrame | None = None,
    method: str = "ridge",
    n_splits: int = 3,
    min_rc_score: float = 0.0,
    seed: int = 0,
) -> ICNResult:
    """Out-of-fold semiparametric residual debiasing for zero-shot ICN outputs."""
    from ..analysis.diagnostics import _align_by_date
    from ..analysis.normalise import _is_time_feature
    from ..utils.cv import blocked_time_cv

    if method not in ("ridge", "extratrees"):
        raise ValueError(f"method must be 'ridge' or 'extratrees', got {method!r}")
    if result.observed is None or result.factual is None:
        raise ValueError("debias_icn_residuals requires result.observed and result.factual")

    met_idx = _align_by_date(df_met)
    if not met_idx.index.is_unique:
        met_idx = (
            met_idx[met_idx.select_dtypes(include=[np.number]).columns].groupby(level=0).mean()
        )
    obs_idx = pd.DatetimeIndex(result.observed.index)
    met_al = met_idx.reindex(obs_idx)
    if met_cols is None:
        use_cols = [
            c
            for c in met_al.columns
            if not _is_time_feature(c)
            and c not in ("observed", "normalised", "level", "paired", "factual", "value")
            and pd.api.types.is_numeric_dtype(met_al[c])
        ]
    else:
        use_cols = [str(c) for c in met_cols]
        missing = [c for c in use_cols if c not in met_al.columns]
        if missing:
            raise KeyError(f"met_cols absent from df_met: {missing}")
    if not use_cols:
        raise ValueError("No numeric meteorological columns available for debiasing")

    obs_arr, fact_arr = (
        result.observed.to_numpy(dtype=float),
        result.factual.reindex(obs_idx).to_numpy(dtype=float),
    )
    X_arr = met_al[use_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(obs_arr) & np.isfinite(fact_arr) & np.all(np.isfinite(X_arr), axis=1)
    n_ok = int(ok.sum())
    if n_ok < 10:
        return replace(
            result,
            diagnostics={
                **result.diagnostics,
                "residual_debias": {
                    "applied": False,
                    "rc_score_before": float("nan"),
                    "rc_score_after": float("nan"),
                    "method": method,
                },
            },
        )

    if pool is None:
        pool_df = met_al.loc[met_al.index[ok], use_cols]
    elif isinstance(pool, MetPool):
        pool_df = pool.df[use_cols]
    elif isinstance(pool, pd.DataFrame):
        pool_df = pool[use_cols]
    else:
        raise TypeError(f"pool must be a MetPool or DataFrame, got {type(pool).__name__}")
    X_pool_df = pool_df.apply(pd.to_numeric, errors="coerce").dropna()
    X_pool = X_pool_df.to_numpy(dtype=float) if len(X_pool_df) else X_arr[ok]

    X_ok, r_ok = X_arr[ok], obs_arr[ok] - fact_arr[ok]
    eff_splits = min(max(2, int(n_splits)), max(2, n_ok // 5))
    folds = (
        list(blocked_time_cv(pd.DataFrame({"date": obs_idx[ok]}), n_splits=eff_splits, embargo=0))
        if (n_ok >= 15 and eff_splits >= 2)
        else [(np.arange(n_ok), np.arange(n_ok))]
    )

    def _fit_predict_folds(
        X_mat: np.ndarray, target_r: np.ndarray, X_p: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c_oof_a = np.full(len(target_r), np.nan)
        c_pl_a = np.full(len(target_r), np.nan)
        delta_a = np.full(len(target_r), np.nan)
        for f_i, (tr_idx, te_idx) in enumerate(folds):
            if method == "ridge":
                x_tr = X_mat[tr_idx]
                mu, sd = (
                    x_tr.mean(axis=0),
                    np.where(x_tr.std(axis=0) > 1e-12, x_tr.std(axis=0), 1.0),
                )
                d_tr = np.column_stack([np.ones(len(tr_idx)), (x_tr - mu) / sd])
                d_te = np.column_stack([np.ones(len(te_idx)), (X_mat[te_idx] - mu) / sd])
                d_pl = np.column_stack([np.ones(len(X_p)), (X_p - mu) / sd])
                reg = np.eye(d_tr.shape[1]) * 1e-4
                reg[0, 0] = 0.0
                coef = np.linalg.solve(d_tr.T @ d_tr + reg, d_tr.T @ target_r[tr_idx])
                c_te, c_pl = d_te @ coef, float(np.mean(d_pl @ coef))
            else:
                from sklearn.ensemble import ExtraTreesRegressor

                reg_et = ExtraTreesRegressor(
                    n_estimators=40,
                    max_depth=8,
                    min_samples_leaf=3,
                    random_state=int(seed) + f_i,
                    n_jobs=1,
                )
                reg_et.fit(X_mat[tr_idx], target_r[tr_idx])
                c_te, c_pl = reg_et.predict(X_mat[te_idx]), float(np.mean(reg_et.predict(X_p)))
            c_oof_a[te_idx], c_pl_a[te_idx], delta_a[te_idx] = c_te, c_pl, c_pl - c_te
        return c_oof_a, c_pl_a, delta_a

    c_oof, c_pl_ok, delta_ok = _fit_predict_folds(X_ok, r_ok, X_pool)
    fin = np.isfinite(c_oof) & np.isfinite(c_pl_ok) & np.isfinite(delta_ok)
    rc_before = _rc_score(r_ok, c_oof, fin)
    if rc_before < float(min_rc_score) or not np.any(fin):
        return replace(
            result,
            diagnostics={
                **result.diagnostics,
                "residual_debias": {
                    "applied": False,
                    "rc_score_before": rc_before,
                    "rc_score_after": rc_before,
                    "method": method,
                    "in_sample_fallback": bool(n_ok < 15),
                },
            },
        )

    r_after = r_ok - np.where(np.isfinite(c_oof), c_oof, 0.0)
    c_after_oof, _, _ = _fit_predict_folds(X_ok, r_after, X_pool)
    rc_after = _rc_score(r_after, c_after_oof, np.isfinite(c_after_oof))

    c_full = np.zeros(len(obs_idx))
    c_pl_full = np.zeros(len(obs_idx))
    delta_full = np.zeros(len(obs_idx))
    c_full[ok] = np.where(np.isfinite(c_oof), c_oof, 0.0)
    c_pl_full[ok] = np.where(np.isfinite(c_pl_ok), c_pl_ok, 0.0)
    delta_full[ok] = np.where(np.isfinite(delta_ok), delta_ok, 0.0)
    # `level` already averages over the resampled weather pool (no current-hour W_t term),
    # so it receives only the pool-mean shift E_{W'}[c(W')]. Additive `paired` retains
    # `Y_t - f(C_t, W_t)` and therefore receives `E_{W'}[c(W')] - c(W_t)`.
    new_level = _named_series(
        result.level + pd.Series(c_pl_full, index=result.level.index), result.level.name
    )
    new_factual = _named_series(
        result.factual + pd.Series(c_full, index=result.factual.index), result.factual.name
    )
    pmode = str(result.diagnostics.get("paired_mode", "additive")).lower()
    lvl_arr = new_level.reindex(obs_idx).to_numpy(dtype=float)
    nf_arr = new_factual.reindex(obs_idx).to_numpy(dtype=float)
    base_paired_arr = result.paired.reindex(obs_idx).to_numpy(dtype=float)
    add_paired = base_paired_arr + delta_full
    if pmode == "log_ratio":
        pos_m = ok & np.isfinite(lvl_arr) & (obs_arr > -1.0) & (lvl_arr > -1.0) & (nf_arr > -1.0)
        paired_vals = np.where(
            pos_m,
            np.expm1(
                np.log1p(np.maximum(obs_arr, -1.0 + 1e-12))
                + np.log1p(np.maximum(lvl_arr, -1.0 + 1e-12))
                - np.log1p(np.maximum(nf_arr, -1.0 + 1e-12))
            ),
            add_paired,
        )
        new_paired = _named_series(
            pd.Series(paired_vals, index=obs_idx).reindex(result.paired.index), result.paired.name
        )
    elif pmode == "ratio":
        pos_m = ok & np.isfinite(lvl_arr) & (nf_arr > 1e-6) & (lvl_arr >= 0.0)
        safe_nf = np.where(pos_m, nf_arr, 1.0)
        paired_vals = np.where(pos_m, obs_arr * (lvl_arr / safe_nf), add_paired)
        new_paired = _named_series(
            pd.Series(paired_vals, index=obs_idx).reindex(result.paired.index), result.paired.name
        )
    else:
        new_paired = _named_series(
            result.paired + pd.Series(delta_full, index=result.paired.index), result.paired.name
        )
    new_we = _named_series(result.observed - new_level, result.weather_effect.name)
    return replace(
        result,
        level=new_level,
        paired=new_paired,
        factual=new_factual,
        weather_effect=new_we,
        diagnostics={
            **result.diagnostics,
            "residual_debias": {
                "applied": True,
                "rc_score_before": rc_before,
                "rc_score_after": rc_after,
                "mean_abs_adjustment": float(np.mean(np.abs(delta_ok[fin]))),
                "mean_pool_shift": float(np.mean(c_pl_ok[fin])),
                "method": method,
                "in_sample_fallback": bool(n_ok < 15),
            },
        },
    )
