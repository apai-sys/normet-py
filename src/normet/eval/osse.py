"""Paired station exports for observing system simulation experiments (OSSEs)."""

from __future__ import annotations

import json
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..core import engine as registry
from ..core.exceptions import ConfigError, DataError, NormetError
from ..core.specs import CausalMetSchema
from ..utils.prepare import add_date_variables
from .benchmarks import SyntheticBenchmark

__all__ = ["OSSEBundle", "OSSEMetrics", "evaluate_osse_counterfactual", "benchmark_engines_matrix"]

_TABLES = (
    "obs_factual",
    "truth_fixed_met",
    "truth_zero_feedback",
    "truth_emissions",
    "met_reanalysis",
    "met_true",
)


def _indexed(frame: pd.DataFrame) -> pd.DataFrame:
    """Canonicalise UTC instants before checking duplicates, including DST overlaps."""
    if not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique:
        raise DataError("Expected a nonempty OSSE table with distinct column names.")
    if not all(isinstance(c, str) and c for c in frame):
        raise DataError("OSSE column names must be nonempty strings.")
    data = frame.copy()
    if isinstance(data.index, pd.DatetimeIndex):
        data = data.rename_axis("date").reset_index()
    elif isinstance(data.index, pd.MultiIndex):
        data = data.reset_index()
    if "time" in data and "date" in data:
        raise DataError("Ambiguous time and date keys.")
    if "time" in data:
        data = data.rename(columns={"time": "date"})
    if "date" not in data or pd.api.types.is_numeric_dtype(data["date"]):
        raise DataError("Expected a datetime index or ISO date/time column.")
    dates = pd.DatetimeIndex(pd.to_datetime(data["date"], utc=True, format="ISO8601"))
    if dates.hasnans:
        raise DataError("Missing OSSE timestamp.")
    data["date"] = dates.tz_localize(None).as_unit("ns")
    keys = ["date"]
    if "site" in data:
        if data["site"].isna().any():
            raise DataError("Missing OSSE site.")
        data["site"] = data["site"].astype(str)
        if data["site"].str.strip().eq("").any():
            raise DataError("Empty OSSE site.")
        keys.append("site")
    if data.duplicated(keys).any():
        raise DataError(f"Duplicate OSSE keys {keys}.")
    return data.set_index(keys).sort_index()


def _xr() -> Any:
    try:
        import xarray
    except ImportError as exc:
        raise ImportError("OSSE NetCDF support requires the optional xarray package.") from exc
    return xarray


@dataclass
class OSSEBundle:
    """Six co-located tables indexed by date or (date, site), plus JSON metadata.

    The first three tables share a concentration column named by the metadata
    target (default value). Supply physical source rates in truth_emissions.
    Only factual observations and reanalysis enter fits. Naive times denote UTC.
    Offset timestamps are converted to UTC.
    """

    obs_factual: pd.DataFrame
    truth_fixed_met: pd.DataFrame
    truth_zero_feedback: pd.DataFrame
    truth_emissions: pd.DataFrame
    met_reanalysis: pd.DataFrame
    met_true: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.metadata = dict(self.metadata)
        for name in _TABLES:
            table = _indexed(getattr(self, name))
            if name != "obs_factual" and not table.index.equals(self.obs_factual.index):
                raise DataError(f"{name} must have exactly the factual date/site keys.")
            if name in _TABLES[:3] and self.target not in table:
                raise DataError(f"{name} lacks concentration column {self.target!r}.")
            if table.shape[1] == 0:
                raise DataError(f"{name} has no data columns.")
            setattr(self, name, table)
        reserved = {
            self.target,
            "event_mask",
            "baseline_true",
            "regime_sign",
            "regime_delta",
            "emissions",
            "factual_true",
            "set",
            *_TABLES,
        }
        if collision := reserved.intersection(self.met_reanalysis):
            raise DataError(f"Reserved truth or target fields in reanalysis: {sorted(collision)}.")
        if "regime_sign" in self.truth_emissions:
            signs = self.truth_emissions["regime_sign"].dropna()
            if not signs.isin([-1, 0, 1]).all():
                raise DataError("regime_sign must be -1, 0 or 1.")
        if (
            "event_mask" in self.truth_emissions
            and not self.truth_emissions["event_mask"].isin([True, False]).all()
        ):
            raise DataError("event_mask must be binary and complete.")

    @property
    def target(self) -> str:
        return str(self.metadata.get("target", "value"))

    @classmethod
    def from_benchmark(cls, benchmark: SyntheticBenchmark) -> OSSEBundle:
        """Package an F7–F10 replay, retaining the true BLH only in the truth tables."""
        truth, target = benchmark.truth, benchmark.target
        if not {"factual_true", "zero_feedback", "emissions"} <= set(truth):
            raise ConfigError("A paired F7–F10 simulation is required.")
        keys = ["date", "site"] if "site" in benchmark.df else ["date"]
        weather = benchmark.df.set_index(keys)[benchmark.met_covariates]
        actual = weather.copy()
        if "blh_true" in truth:
            actual["blh"] = truth["blh_true"]
        return cls(
            truth[["observed"]].rename(columns={"observed": target}),
            truth[["emission_true", "baseline_true"]].rename(columns={"emission_true": target}),
            truth[["zero_feedback", "factual_true"]].rename(columns={"zero_feedback": target}),
            truth[
                [
                    c
                    for c in (
                        "emissions",
                        "event_mask",
                        "regime_sign",
                        "regime_delta",
                        "regime",
                        "VOC",
                        "spillover_true",
                        "sbl",
                    )
                    if c in truth
                ]
            ],
            weather,
            actual,
            {**benchmark.metadata, "family": benchmark.family, "target": target},
        )

    @classmethod
    def from_ctm_exports(
        cls,
        files: Mapping[str, str | Path],
        *,
        columns: Mapping[str, Mapping[str, str]],
        metadata: Mapping[str, Any],
    ) -> OSSEBundle:
        """Select fields from co-located WRF-Chem, GEOS-Chem or CMAQ runs.

        Map each standard table to its file and its desired column names to
        source fields, including date and optionally site. Files may be shared.
        Clocks must be decoded, with WRF-style YYYY-MM-DD_HH:MM:SS also accepted.
        Grid sampling and unit conversion belong upstream.
        """
        if set(files) != set(_TABLES) or set(columns) != set(_TABLES):
            raise ConfigError("Specify files and columns for all six paired tables.")
        tables = {}
        for name in _TABLES:
            path, mapping = Path(files[name]), columns[name]
            if "date" not in mapping or len(set(mapping.values())) != len(mapping):
                raise ConfigError(f"{name} needs date and distinct source fields.")
            fields = list(mapping.values())
            if path.suffix.lower() in (".nc", ".nc4"):
                with _xr().open_dataset(path) as ds:
                    axes = [mapping[k] for k in ("date", "site") if k in mapping]
                    if any(axis not in ds.variables or ds[axis].ndim != 1 for axis in axes):
                        raise DataError(
                            "Expected labelled one-dimensional time and station coordinates."
                        )
                    dims = {ds[axis].dims[0] for axis in axes}
                    variables = [k for k in fields if k not in axes]
                    if any(set(ds[k].dims) != dims for k in variables):
                        raise DataError("Select station series before importing gridded CTM data.")
                    raw = ds[fields].to_dataframe().reset_index()
            elif path.suffix.lower() == ".csv":
                identifiers: dict[Hashable, type[str]] = (
                    {mapping["site"]: str} if "site" in mapping else {}
                )
                raw = pd.read_csv(
                    path,
                    usecols=fields,
                    dtype=identifiers,
                    float_precision="round_trip",
                    keep_default_na=False,
                    na_values=[""],
                )
            elif path.suffix.lower() == ".parquet":
                raw = pd.read_parquet(path, columns=fields)
            else:
                raise ConfigError(f"Unsupported CTM file {path.name!r}.")
            table = raw[fields].rename(columns={src: dst for dst, src in mapping.items()})
            if pd.api.types.is_string_dtype(table["date"]):
                table["date"] = table["date"].str.replace("_", "T", n=1, regex=False)
            tables[name] = table
        return cls(**tables, metadata=dict(metadata))

    def to_xarray(self) -> Any:
        """Export a rectangular time × site grid with table-prefixed variables."""
        xr = _xr()
        idx = self.obs_factual.index
        if isinstance(idx, pd.MultiIndex) and len(idx) != len(idx.levels[0]) * len(idx.levels[1]):
            raise DataError(
                "NetCDF requires a rectangular station grid. Use CSV or Parquet for ragged data."
            )
        combined = pd.concat(
            [getattr(self, name).add_prefix(f"{name}__") for name in _TABLES], axis=1
        )
        ds = xr.Dataset.from_dataframe(combined).rename({"date": "time"})
        ds.attrs["metadata"] = json.dumps(self.metadata, allow_nan=False)
        return ds

    @classmethod
    def from_xarray(cls, dataset: Any) -> OSSEBundle:
        """Read a labelled export in the layout of to_xarray."""
        if not isinstance(dataset, _xr().Dataset) or set(dataset.dims) not in (
            {"time"},
            {"time", "site"},
        ):
            raise DataError("Expected time and optionally site dimensions.")
        if not set(dataset.dims).issubset(dataset.indexes):
            raise DataError("Paired NetCDF dimensions need explicit coordinate labels.")
        if any(set(v.dims) != set(dataset.dims) for v in dataset.data_vars.values()):
            raise DataError("All paired variables must cover the same dimensions.")
        tables = {}
        for name in _TABLES:
            prefix = f"{name}__"
            fields = [c for c in dataset.data_vars if c.startswith(prefix)]
            if not fields:
                raise DataError(f"Missing NetCDF variables for {name}.")
            tables[name] = (
                dataset[fields]
                .reset_coords(drop=True)
                .to_dataframe()
                .reset_index()
                .rename(columns={k: k.removeprefix(prefix) for k in fields})
            )
        return cls(**tables, metadata=json.loads(dataset.attrs.get("metadata", "{}")))

    def write(self, path: str | Path, *, format: str | None = None) -> None:
        """Write a CSV/Parquet directory or a single NetCDF file (.nc)."""
        dest = Path(path)
        fmt = format or ("netcdf" if dest.suffix == ".nc" else "parquet")
        if fmt == "netcdf":
            self.to_xarray().to_netcdf(dest)
            return
        if fmt not in ("csv", "parquet"):
            raise ConfigError(f"Unsupported OSSE format {fmt!r}.")
        metadata = json.dumps(self.metadata, allow_nan=False, indent=2)
        dest.mkdir(parents=True, exist_ok=True)
        for name in _TABLES:
            table = getattr(self, name).reset_index()
            file = dest / f"{name}.{fmt}"
            if fmt == "csv":
                table.to_csv(file, index=False)
            else:
                table.to_parquet(file, index=False)
        (dest / "metadata.json").write_text(metadata, encoding="utf-8")

    @classmethod
    def read(cls, path: str | Path, *, format: str | None = None) -> OSSEBundle:
        """Load a bundle. Directory exports may omit metadata for the default schema."""
        src = Path(path)
        if format == "netcdf" or (format is None and src.is_file()):
            with _xr().open_dataset(src) as ds:
                return cls.from_xarray(ds)
        if format is None:
            choices = [ext for ext in ("csv", "parquet") if (src / f"obs_factual.{ext}").exists()]
            if len(choices) != 1:
                raise ConfigError("Expected exactly one OSSE layout. Specify format explicitly.")
            format = choices[0]
        if format not in ("csv", "parquet"):
            raise ConfigError(f"Unsupported OSSE format {format!r}.")
        tables = {}
        for name in _TABLES:
            file = src / f"{name}.{format}"
            tables[name] = (
                pd.read_csv(
                    file,
                    float_precision="round_trip",
                    dtype={"site": str},
                    keep_default_na=False,
                    na_values=[""],
                )
                if format == "csv"
                else pd.read_parquet(file)
            )
        meta = src / "metadata.json"
        return cls(
            **tables, metadata=json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
        )


@dataclass(frozen=True)
class OSSEMetrics:
    """Paired scores. Undefined metrics are NaN with reasons in unavailable."""

    n: int
    cere: float
    cere_pct: float
    shock_attenuation_bias_pct: float
    feedback_misattribution_error: float
    tail_p98_bias: float
    exceedance_day_bias: float
    regime_flip_sign_accuracy: float
    factual_r2: float
    emissions_rmse: float
    unavailable: dict[str, str]


def _values(series: pd.Series) -> np.ndarray:
    arr = series.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(arr).any():
        raise DataError(f"Infinite values in {series.name!r}.")
    return arr


def _shock(
    truth: pd.DataFrame,
    pred: pd.DataFrame,
    flags: pd.Series,
    target: str,
    col: str,
) -> float:
    """Pair sites before pooling contrasts. Never treat post-event carryover as baseline."""
    frame = pd.DataFrame(
        {
            "true": _values(truth[target]),
            "estimate": _values(pred[col]),
            "event": flags.astype(bool),
        },
        index=truth.index,
    )
    matched = "baseline" in pred
    if matched:
        if "baseline_true" not in truth:
            raise DataError("A paired baseline requires baseline_true in truth_fixed_met.")
        frame["true"] -= _values(truth["baseline_true"])
        frame["estimate"] -= _values(pred["baseline"])
    groups = (
        frame.groupby(level="site") if isinstance(frame.index, pd.MultiIndex) else [(None, frame)]
    )
    contrasts = []
    for _, station in groups:
        event = station.loc[station.event, ["true", "estimate"]]
        if event.empty:
            continue
        if not station.loc[event.index[0] : event.index[-1], "event"].all():
            raise DataError("Score disjoint shock windows separately.")
        during = event.dropna()
        if during.empty:
            continue
        contrast = during.mean()
        if not matched:
            before = (
                station.loc[station.index < event.index[0], ["true", "estimate"]]
                .tail(len(event))
                .dropna()
            )
            if before.empty:
                continue
            contrast -= before.mean()
        contrasts.append(contrast.to_numpy(dtype=float))
    if not contrasts:
        return np.nan
    actual, estimated = np.mean(contrasts, axis=0)
    return float(100 * (1 - estimated / actual)) if abs(actual) > 1e-12 else np.nan


def evaluate_osse_counterfactual(
    bundle: OSSEBundle,
    result: pd.DataFrame | registry.CounterfactualResult,
    *,
    col: str = "normalised",
    threshold: float | None = None,
) -> OSSEMetrics:
    """Compare fixed-weather recovery to factual prediction on matching keys.

    CERE is RMSE against fixed-met concentration. A separate emissions_rmse
    requires a direct source estimate. Optional predictions are factual,
    baseline (paired no-policy level), delta_feedback, emissions and
    regime_delta (signed response to the same probe as the simulation).
    Tail bias uses the linear empirical P98. Exceedances count site-days
    whose mean strictly exceeds threshold. All biases are estimate minus
    truth except attenuation, positive for a weakened shock.
    """
    if isinstance(result, registry.CounterfactualResult):
        if result.metadata.get("status") == "unavailable":
            raise DataError(str(result.metadata.get("reason", "Engine declined evaluation.")))
        result = result.to_normet_frame(bundle.target if len(result.species) > 1 else None)
    pred = _indexed(result)
    fixed, labels = bundle.truth_fixed_met, bundle.truth_emissions
    if pred.index.names != fixed.index.names or not pred.index.isin(fixed.index).all():
        raise DataError("Predictions must use a subset of the paired date/site keys.")
    if col not in pred:
        raise DataError(f"Missing counterfactual column {col!r}.")
    pred = pred.reindex(fixed.index)
    y, estimate = _values(fixed[bundle.target]), _values(pred[col])
    valid = np.isfinite(y) & np.isfinite(estimate)
    if not valid.any():
        raise DataError("No finite paired counterfactual estimates.")
    errors = estimate[valid] - y[valid]
    cere = float(np.sqrt(np.mean(errors**2)))
    scale = float(np.mean(np.abs(y[valid])))
    unavailable: dict[str, str] = {}

    def score(name: str, value: float, reason: str) -> float:
        if not np.isfinite(value):
            unavailable[name] = reason
        return float(value)

    factual = _values(bundle.obs_factual[bundle.target])
    r2 = shock = feedback = days = accuracy = flux = np.nan
    if "factual" in pred:
        forecast = _values(pred["factual"])
        ok = valid & np.isfinite(forecast) & np.isfinite(factual)
        if ok.sum() >= 2 and np.var(factual[ok]) > 0:
            r2 = 1 - np.mean((forecast[ok] - factual[ok]) ** 2) / np.var(factual[ok])
    if "event_mask" in labels and not bundle.metadata.get("null_control"):
        shock = _shock(fixed, pred, labels["event_mask"], bundle.target, col)
    if "delta_feedback" in pred:
        zero = bundle.truth_zero_feedback
        true_delta = _values(zero.get("factual_true", bundle.obs_factual[bundle.target])) - _values(
            zero[bundle.target]
        )
        diff = _values(pred["delta_feedback"]) - true_delta
        ok = valid & np.isfinite(diff)
        if ok.any():
            feedback = np.mean(np.abs(diff[ok]))
    if "emissions" in pred and "emissions" in labels:
        diff = _values(pred["emissions"]) - _values(labels["emissions"])
        ok = valid & np.isfinite(diff)
        if ok.any():
            flux = np.sqrt(np.mean(diff[ok] ** 2))
    if "regime_delta" in pred and "regime_sign" in labels:
        response, sign = _values(pred["regime_delta"]), _values(labels["regime_sign"])
        ok = valid & np.isfinite(response) & np.isfinite(sign) & (sign != 0)
        if ok.any():
            accuracy = np.mean(np.sign(response[ok]) == sign[ok])
    if threshold is not None:
        if not np.isfinite(threshold):
            raise ConfigError("threshold must be finite.")
        idx = fixed.index
        keys: list[pd.Index] = [pd.DatetimeIndex(idx.get_level_values("date")).normalize()]
        if isinstance(idx, pd.MultiIndex):
            keys.append(idx.get_level_values("site"))
        paired = pd.DataFrame({"true": y, "estimate": estimate, "valid": valid}, index=idx)
        grouped = paired.groupby(keys)
        daily = grouped.mean().loc[grouped.valid.all()]
        if len(daily):
            days = (daily.estimate > threshold).sum() - (daily.true > threshold).sum()
    return OSSEMetrics(
        n=int(valid.sum()),
        cere=cere,
        cere_pct=score(
            "cere_pct", 100 * cere / scale if scale else np.nan, "Zero mean absolute truth."
        ),
        shock_attenuation_bias_pct=score(
            "shock_attenuation_bias_pct", shock, "Need a non-null event and identifiable contrast."
        ),
        feedback_misattribution_error=score(
            "feedback_misattribution_error", feedback, "Need paired delta_feedback."
        ),
        tail_p98_bias=float(np.quantile(estimate[valid], 0.98) - np.quantile(y[valid], 0.98)),
        exceedance_day_bias=score(
            "exceedance_day_bias", days, "Need a threshold and complete paired site-days."
        ),
        regime_flip_sign_accuracy=score(
            "regime_flip_sign_accuracy", accuracy, "Need regime_delta and nonzero regime_sign."
        ),
        factual_r2=score(
            "factual_r2", r2, "Need factual predictions and nonconstant observations."
        ),
        emissions_rmse=score("emissions_rmse", flux, "Need estimates and truth in source units."),
        unavailable=unavailable,
    )


def _score_last_folds(
    engine: registry.CounterfactualEngine,
    fit: registry.EngineFit,
    test: pd.DataFrame,
    intervention: Mapping[str, Any],
) -> pd.DataFrame:
    """Use only final folds, each trained entirely on the original prefix."""
    splits = int(intervention.get("n_splits", fit.options.get("n_splits", 5)))
    if splits < 2:
        raise ConfigError("Crossfit needs at least two folds.")
    target = fit.species[0]
    # The adapter drops missing outcomes before splitting unique times.
    # With k folds, at least (k-1)*b training rows ensure all b new rows
    # belong to the final fold. Other folds are never used for scoring.
    width = int(fit.df[target].notna().sum()) // (splits - 1)
    if width < 1:
        raise DataError("Not enough calibration rows for crossfit.")
    frames = []
    for start in range(0, len(test), width):
        block = test.iloc[start : start + width]
        if block[target].isna().all():
            continue
        rows = pd.concat([fit.df, block], ignore_index=True)
        result = engine.intervene(replace(fit, df=rows), **intervention)
        frame = _indexed(result.to_normet_frame())
        current = frame.loc[frame.index.isin(block["date"])]
        if not current["fold"].eq(splits - 1).all():
            raise DataError("Crossfit evaluation rows escaped the terminal fold.")
        frames.append(current)
    if not frames:
        raise DataError("No observed outcomes in the evaluation block.")
    return pd.concat(frames)


def _run_station(
    name: str,
    station: pd.DataFrame,
    target: str,
    cutoff: pd.Timestamp,
    fit_options: Mapping[str, Any],
    intervene_options: Mapping[str, Any],
) -> pd.DataFrame:
    """Dispatch by registry. Keep engine-specific preparation local to one station."""
    engine = registry.resolve_engine(name)
    fit_kw, intervention = dict(fit_options), dict(intervene_options)
    weather = [str(c) for c in station if c != target]
    features = list(weather)
    train = station.loc[station.index < cutoff].reset_index()
    test = station.loc[station.index >= cutoff].reset_index()
    if train.empty or test.empty:
        raise DataError("Each station needs both calibration and evaluation rows.")
    if {"resample_df", "pool_df", "resample_pools"}.intersection(
        fit_kw.keys() | intervention.keys()
    ):
        raise ConfigError("The matrix reserves the historical weather pool.")
    if engine.name in ("tree", "dml"):
        options = (
            intervention if engine.name == "dml" and "model_config" in intervention else fit_kw
        )
        settings = dict(options.get("model_config") or {})
        if settings.setdefault("cv_strategy", "blocked") != "blocked":
            raise ConfigError("OSSE regression requires blocked tuning.")
        options["model_config"] = settings
    if engine.capabilities().supports_sparse_shocks:
        # An inverse smoother needs the observed record. Explicit split labels
        # freeze calibration before the held-out reconstruction interval.
        labelled = station.reset_index().assign(
            set=np.where(station.index < cutoff, "training", "testing")
        )
        fit = engine.fit(labelled, target, covariates=features, **fit_kw)
    elif engine.name == "exogenous_iv":
        # The IV adapter implements its own expanding-window two-stage splits.
        schema = fit_kw.get("schema") or CausalMetSchema.infer_from_columns(weather)
        features = [*schema.exogenous_synoptic, *schema.feedback_prone]
        fit = engine.fit(station.reset_index(), target, covariates=features, **fit_kw)
    else:
        if engine.name == "tree":
            if fit_kw.setdefault("split_method", "ts") != "ts":
                raise ConfigError("OSSE tree calibration requires split_method='ts'.")
            fit_kw.setdefault("impute", "train_median")
            fit_kw.setdefault("train_fraction", 1.0)
            features.extend(["date_unix", "day_julian", "weekday", "hour"])
        fit = engine.fit(train, target, covariates=features, **fit_kw)
        if engine.name == "tree":
            test = add_date_variables(test.rename(columns={target: "value"}))
            if fit.options.get("log_transform"):
                test["value"] = np.log1p(test["value"])
            intervention["resample_df"] = fit.df
            intervention.setdefault("paired", True)
        elif engine.name in ("world_model", "icn"):
            intervention["resample_df"] = train
            if engine.name == "icn":
                test = station.copy()
        elif engine.name == "dml" and fit.model is None:
            if getattr(engine, "crossfit", False):
                return _score_last_folds(engine, fit, test, intervention)
            # This protocol defers training until intervene. A replacement
            # frame would train the time head on the evaluation outcomes.
            raise ConfigError(
                "Deferred DML has no frozen holdout predictor. Score independent predictions with evaluate_osse_counterfactual."
            )
        fit = replace(fit, df=test)
    result = engine.intervene(fit, **intervention)
    if result.metadata.get("status") == "unavailable":
        raise DataError(str(result.metadata.get("reason", "Engine declined evaluation.")))
    frame = _indexed(result.to_normet_frame())
    if not frame.index.isin(station.index).all():
        raise DataError("Engine returned unknown station dates.")
    return frame.loc[frame.index >= cutoff]


def benchmark_engines_matrix(
    bundle: OSSEBundle,
    engines: Sequence[str],
    *,
    train_fraction: float = 0.4,
    threshold: float | None = None,
    col: str = "normalised",
    fit_options: Mapping[str, Mapping[str, Any]] | None = None,
    intervene_options: Mapping[str, Mapping[str, Any]] | None = None,
) -> pd.DataFrame:
    """Fit registered engines per station and score the same chronological suffix.

    Options are keyed by requested registry name or alias. Only observations
    and reanalysis are visible to engines. Failures are reported per engine.
    The cutoff is determined from the clock alone, never from the policy labels.
    """
    if isinstance(engines, str) or not engines or len(set(engines)) != len(engines):
        raise ConfigError("Pass distinct registered names in engines.")
    if threshold is not None and not np.isfinite(threshold):
        raise ConfigError("threshold must be finite.")
    if not 0 < train_fraction < 1:
        raise ConfigError("train_fraction must lie strictly between zero and one.")
    fit_options, intervene_options = fit_options or {}, intervene_options or {}
    if unused := (fit_options.keys() | intervene_options.keys()) - set(engines):
        raise ConfigError(f"Options for unrequested engines: {sorted(unused)}.")
    data = bundle.obs_factual[[bundle.target]].join(bundle.met_reanalysis)
    dates = pd.DatetimeIndex(data.index.get_level_values("date")).unique()
    split = int(len(dates) * train_fraction)
    if not 0 < split < len(dates):
        raise DataError("Need at least one training and one evaluation timestamp.")
    cutoff = dates[split]
    sites = (
        data.index.get_level_values("site").unique()
        if isinstance(data.index, pd.MultiIndex)
        else [None]
    )
    rows: list[dict[str, Any]] = []
    for name in engines:
        row: dict[str, Any] = {"engine": name, "test_start": cutoff}
        try:
            parts = []
            for site in sites:
                station = (
                    data
                    if site is None
                    else data.loc[data.index.get_level_values("site") == site].droplevel("site")
                )
                part = _run_station(
                    name,
                    station,
                    bundle.target,
                    cutoff,
                    fit_options.get(name, {}),
                    intervene_options.get(name, {}),
                )
                if site is not None:
                    part = part.assign(site=site).set_index("site", append=True)
                parts.append(part)
            metrics = evaluate_osse_counterfactual(
                bundle, pd.concat(parts), col=col, threshold=threshold
            )
            row.update(status="completed", reason=None, **asdict(metrics))
        except (NormetError, ValueError, ImportError, TypeError, RuntimeError, OSError) as exc:
            row.update(status="unavailable", reason=str(exc), n=0)
        rows.append(row)
    columns = ["engine", "test_start", "status", "reason", *OSSEMetrics.__dataclass_fields__]
    return pd.DataFrame(rows, columns=columns).set_index("engine")
