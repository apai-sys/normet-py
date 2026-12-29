"""Portable column roles, reference climates and engine choices for normalisation."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from datetime import datetime
from types import MappingProxyType
from typing import Any, ClassVar, Literal, TypeVar, cast

from ._choices import INTEGRATION_METHODS
from .exceptions import ConfigError

__all__ = [
    "CausalMetSchema",
    "ReferenceClimateSpec",
    "EngineSpec",
    "TreeEngineSpec",
    "DMLEngineSpec",
    "ICNEngineSpec",
    "WorldModelEngineSpec",
]

_S = TypeVar("_S", bound="_Spec")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ConfigError(f"Duplicate JSON key {key!r}.")
        result[key] = value
    return result


def _json_copy(value: Any, *, freeze: bool = False) -> Any:
    """Reject objects and non-string keys that JSON would drop or silently coerce."""
    if isinstance(value, Mapping):
        if not all(isinstance(k, str) for k in value):
            raise ConfigError("JSON object keys must be strings.")
        data = {k: _json_copy(v, freeze=freeze) for k, v in value.items()}
        return MappingProxyType(data) if freeze else data
    if isinstance(value, (tuple, list)):
        items = [_json_copy(v, freeze=freeze) for v in value]
        return tuple(items) if freeze else items
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ConfigError(f"Expected finite JSON data, got {type(value).__name__}.")


@dataclass(frozen=True)
class _Spec:
    def to_dict(self) -> dict[str, Any]:
        """Return independent JSON data, including the concrete engine kind."""
        result = {f.name: _json_copy(getattr(self, f.name)) for f in fields(self)}
        if isinstance(self, EngineSpec):
            result["kind"] = self.kind
        return result

    def to_json(self) -> str:
        """Encode as a JSON object without opaque Python objects or NaN."""
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)

    @classmethod
    def from_dict(cls: type[_S], payload: Mapping[str, Any]) -> _S:
        """Revalidate all fields and reject unknown keys and mismatched engine kinds."""
        if not isinstance(payload, Mapping):
            raise ConfigError(f"{cls.__name__} expects a JSON object.")
        options = dict(payload)
        if issubclass(cls, EngineSpec):
            kind = options.pop("kind", None)
            for variant in _ENGINES:
                if kind == variant.kind and issubclass(variant, cls):
                    cls = cast(type[_S], variant)
                    break
            else:
                raise ConfigError(f"Invalid engine kind {kind!r} for {cls.__name__}.")
        if unknown := set(options) - {f.name for f in fields(cls)}:
            raise ConfigError(f"Unknown {cls.__name__} fields {unknown}.")
        return cls(**options)

    @classmethod
    def from_json(cls: type[_S], text: str) -> _S:
        """Decode and validate a JSON specification."""
        try:
            payload = json.loads(text, object_pairs_hook=_unique_object)
        except (ValueError, TypeError) as exc:
            raise ConfigError(f"Invalid {cls.__name__} JSON.") from exc
        return cls.from_dict(payload)


def _name(key: str, value: object) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ConfigError(f"{key} must contain non-empty names without surrounding whitespace.")
    return value


def _names(key: str, values: object) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)):
        raise ConfigError(f"{key} must be an ordered sequence of column names.")
    result = tuple(_name(key, c) for c in values)
    if len(set(result)) != len(result):
        raise ConfigError(f"Duplicate column in {key}.")
    return result


def _integer(key: str, value: object, minimum: int = 1) -> None:
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, int) or value < minimum
    ):
        raise ConfigError(f"{key} must be an integer >= {minimum}.")


def _number(key: str, value: object) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ConfigError(f"{key} must be a finite number.")


_WEATHER = (
    "exogenous_synoptic",
    "local_dispersion",
    "feedback_prone",
    "dual_mediation",
    "transport_footprints",
)
_ROLES = (*_WEATHER, "conservative_tracers", "chemical_family", "calendar")


@dataclass(frozen=True)
class CausalMetSchema(_Spec):
    """Column roles for a single intervention.

    Local wind or feedback-sensitive temperature can also mediate emissions.
    Other roles are mutually exclusive. ``covariates`` can specify model order
    and extra fixed controls. ``variables_resample`` selects a weather subset.
    Inference recognises names only and cannot establish exogeneity.
    """

    exogenous_synoptic: tuple[str, ...] = ()
    local_dispersion: tuple[str, ...] = ()
    feedback_prone: tuple[str, ...] = ()
    dual_mediation: tuple[str, ...] = ()
    conservative_tracers: tuple[str, ...] = ()
    chemical_family: tuple[str, ...] = ()
    transport_footprints: tuple[str, ...] = ()
    calendar: tuple[str, ...] = ()
    inferred: bool = False
    covariates: tuple[str, ...] | None = None
    variables_resample: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.inferred, bool):
            raise ConfigError("inferred must be a boolean.")
        owners: dict[str, str] = {}
        for role in _ROLES:
            cols = _names(role, getattr(self, role))
            object.__setattr__(self, role, cols)
            for col in cols:
                previous = owners.setdefault(col, role)
                if previous != role and not (
                    role == "dual_mediation" and previous in ("local_dispersion", "feedback_prone")
                ):
                    raise ConfigError(f"{col!r} conflicts between {previous} and {role}.")
        order = tuple(owners) if self.covariates is None else _names("covariates", self.covariates)
        if missing := owners.keys() - set(order):
            raise ConfigError(f"Role columns missing from covariates: {sorted(missing)}.")
        object.__setattr__(self, "covariates", order)
        if self.variables_resample is not None:
            selection = _names("variables_resample", self.variables_resample)
            if bad := set(selection) - set(order):
                raise ConfigError(f"Unknown variables_resample: {sorted(bad)}.")
            fixed = set(self.calendar + self.chemical_family + self.conservative_tracers)
            if conflicts := fixed.intersection(selection):
                raise ConfigError(f"Cannot resample fixed columns {sorted(conflicts)}.")
            object.__setattr__(self, "variables_resample", selection)

    @property
    def weather(self) -> tuple[str, ...]:
        """Weather columns in predictor order, counting dual roles once."""
        met = {col for role in _WEATHER for col in getattr(self, role)}
        return tuple(c for c in self.covariates or () if c in met)

    @classmethod
    def infer_from_columns(cls, cols: Iterable[str]) -> CausalMetSchema:
        """Infer common ERA5 and station names, retaining spelling and column order.

        Unknown names remain unclassified controls. Pass predictor names only.
        """
        from .met_coords import _DIRECTIONS, _is_time_feature

        if isinstance(cols, (str, bytes, set, frozenset, Mapping)) or not isinstance(
            cols, Iterable
        ):
            raise ConfigError("cols must be an ordered iterable of column names.")
        order = _names("cols", tuple(cols))
        roles: dict[str, list[str]] = {key: [] for key in _ROLES}
        for col in order:
            key = col.lower().removesuffix("_era5")
            if _is_time_feature(col) or key in {"date", "time", "timestamp", "datetime"}:
                roles["calendar"].append(col)
            elif key in {"ssrdc", "geostrophic_wind", "subsidence"} or re.fullmatch(
                r"(?:z|u|v|w|ug|vg|omega|gh|geopotential)_?(?:500|850)(?:_?hpa)?", key
            ):
                roles["exogenous_synoptic"].append(col)
            elif key in {"co", "bc", "nox", "rn222"}:
                roles["conservative_tracers"].append(col)
            elif key in {"no", "no2", "o3", "ox", "no3", "hno3", "nh3", "nh4", "so4"}:
                roles["chemical_family"].append(col)
            elif key.startswith(("footprint_", "fp_", "traj_", "trajectory_")):
                roles["transport_footprints"].append(col)
            else:
                wind = key in {"ws", "ws10", "wind_speed", "wind_speed_10m", "wspd"}
                thermal = key in {"temp", "temperature", "t2m", "temperature_2m"}
                if wind or key in _DIRECTIONS or key in {"u10", "v10", "stability"}:
                    roles["local_dispersion"].append(col)
                if thermal or key in {"ssrd", "blh", "pblh", "boundary_layer_height"}:
                    roles["feedback_prone"].append(col)
                if (
                    wind
                    or thermal
                    or key
                    in {
                        "rh",
                        "humidity",
                        "relative_humidity",
                        "rain",
                        "precip",
                        "precipitation",
                        "tp",
                    }
                ):
                    roles["dual_mediation"].append(col)
        return cls(inferred=True, covariates=order, **{k: tuple(v) for k, v in roles.items()})


@dataclass(frozen=True)
class ReferenceClimateSpec(_Spec):
    """Reference population for weather draws.

    A fixed reference uses one named runtime pool or an inclusive pair of ISO
    timestamps in the record. A shifting reference needs a positive width in
    years. The penalty design requires both references. Scenario offsets are
    finite additive shifts in the input columns' units.
    """

    mode: Literal[
        "record",
        "static_climatology",
        "shifting_climatology",
        "dual_climate_penalty",
        "scenario_shift",
    ] = "record"
    static_pool: str | None = None
    static_window: tuple[str, str] | None = None
    shifting_window_years: int | None = None
    scenario_shifts: Mapping[str, float] | None = None
    stratify_by: str | tuple[str, ...] | None = None
    conditional_k: int | None = None
    pool_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in (
            "record",
            "static_climatology",
            "shifting_climatology",
            "dual_climate_penalty",
            "scenario_shift",
        ):
            raise ConfigError(f"Unknown climate mode {self.mode!r}.")
        static = self.mode in ("static_climatology", "dual_climate_penalty")
        shifting = self.mode in ("shifting_climatology", "dual_climate_penalty")
        sources = int(self.static_pool is not None) + int(self.static_window is not None)
        if sources != int(static):
            raise ConfigError(
                f"{self.mode} requires {int(static)} of static_pool and static_window."
            )
        if self.static_pool is not None:
            _name("static_pool", self.static_pool)
        names = _names("pool_names", self.pool_names)
        if names and not (
            self.mode == "record"
            or self.mode == "static_climatology"
            and self.static_pool == "resample_df"
        ):
            raise ConfigError("Separate pool_names require a record or resample_df base pool.")
        object.__setattr__(self, "pool_names", names)
        if self.static_window is not None:
            window = _names("static_window", self.static_window)
            if not all(
                re.fullmatch(
                    r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-]\d{2}:\d{2})?)?",
                    v,
                )
                for v in window
            ):
                raise ConfigError("static_window requires ISO dates or timestamps.")
            try:
                start, end = (
                    datetime.fromisoformat(v[:-1] + "+00:00" if v.endswith("Z") else v)
                    for v in window
                )
                if start >= end:
                    raise ValueError
            except (ValueError, TypeError) as exc:
                raise ConfigError("static_window needs two increasing ISO timestamps.") from exc
            object.__setattr__(self, "static_window", window)
        if shifting != (self.shifting_window_years is not None):
            raise ConfigError(
                f"shifting_window_years is required only for shifting and dual modes, got {self.mode}."
            )
        _integer("shifting_window_years", self.shifting_window_years)
        if (self.mode == "scenario_shift") != (self.scenario_shifts is not None):
            raise ConfigError("scenario_shifts is required exclusively for scenario_shift.")
        if self.scenario_shifts is not None:
            if not isinstance(self.scenario_shifts, Mapping) or not self.scenario_shifts:
                raise ConfigError("scenario_shifts must be a non-empty column to offset mapping.")
            shifts = {
                _name("scenario_shifts", k): _number("scenario_shifts", v)
                for k, v in self.scenario_shifts.items()
            }
            object.__setattr__(self, "scenario_shifts", MappingProxyType(shifts))
        if self.stratify_by is not None:
            raw = (self.stratify_by,) if isinstance(self.stratify_by, str) else self.stratify_by
            if not (strata := _names("stratify_by", raw)):
                raise ConfigError("stratify_by requires at least one column.")
            object.__setattr__(self, "stratify_by", strata)
        _integer("conditional_k", self.conditional_k)


_Method = Literal["auto", "fast", "quantized", "exact", "mc"]


@dataclass(frozen=True, kw_only=True)
class EngineSpec(_Spec):
    """Base for portable engine options. Use a concrete variant to configure a run.

    Omitted options use the pipeline defaults. The JSON ``kind`` discriminator
    lets ``EngineSpec.from_json`` recover the concrete variant.
    """

    kind: ClassVar[str]
    backend: str
    n_samples: int | None = None
    seed: int | None = None
    paired: bool | Literal["ratio", "log_ratio", "additive"] | None = None
    return_quantiles: tuple[float, ...] | None = None
    model_config: Mapping[str, Any] | None = None
    embargo: int | None = None

    def __post_init__(self) -> None:
        if type(self) not in _ENGINES:
            raise ConfigError("Choose a concrete EngineSpec.")
        _name("backend", self.backend)
        _integer("n_samples", self.n_samples)
        _integer("seed", self.seed, 0)
        _integer("embargo", self.embargo, 0)
        if (
            self.paired is not None
            and not isinstance(self.paired, bool)
            and (
                self.kind in ("icn", "world_model")
                or self.paired not in ("additive", "ratio", "log_ratio")
            )
        ):
            raise ConfigError(f"Invalid paired option for {self.kind}.")
        if self.return_quantiles is not None:
            if not isinstance(self.return_quantiles, (tuple, list)) or not self.return_quantiles:
                raise ConfigError("return_quantiles must be a non-empty sequence.")
            qs = tuple(_number("return_quantiles", q) for q in self.return_quantiles)
            if any(q < 0 or q > 1 for q in qs) or len({round(q * 1000) for q in qs}) != len(qs):
                raise ConfigError("return_quantiles must be in [0, 1] with distinct column names.")
            object.__setattr__(self, "return_quantiles", qs)
        if self.model_config is not None:
            if not isinstance(self.model_config, Mapping):
                raise ConfigError("model_config must be a mapping of JSON settings.")
            object.__setattr__(self, "model_config", _json_copy(self.model_config, freeze=True))


@dataclass(frozen=True, kw_only=True)
class _IntegratedEngineSpec(EngineSpec):
    method: _Method | None = None
    cv_folds: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.method is not None and self.method not in INTEGRATION_METHODS:
            raise ConfigError(f"Invalid integration method {self.method!r}.")
        _integer("cv_folds", self.cv_folds, 2)
        if self.method in ("exact", "fast", "quantized") and self.n_samples is not None:
            raise ConfigError("n_samples is a Monte Carlo budget and requires auto or mc.")


@dataclass(frozen=True, kw_only=True)
class _RegressionSpec(_IntegratedEngineSpec):
    backend: str = "flaml"
    n_strata: int | None = None
    n_anchors: int | None = None
    log_transform: bool | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.backend not in ("flaml", "lightgbm"):
            raise ConfigError(f"Invalid {self.kind} regression backend {self.backend!r}.")
        _integer("n_strata", self.n_strata, 2)
        _integer("n_anchors", self.n_anchors, 0)
        if self.method in ("mc", "exact") and (
            self.n_anchors is not None or self.n_strata is not None
        ):
            raise ConfigError("n_anchors and n_strata require quadrature or auto.")
        if self.method == "exact" and self.return_quantiles:
            raise ConfigError("Exact tree integration does not support return_quantiles.")
        if self.log_transform is not None and not isinstance(self.log_transform, bool):
            raise ConfigError("log_transform must be a boolean.")


@dataclass(frozen=True, kw_only=True)
class TreeEngineSpec(_RegressionSpec):
    """Fitted regression with optional blocked cross-fitting."""

    kind = "tree"
    cross_fit: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_folds(self.cross_fit, self.cv_folds)


def _check_folds(cross_fit: bool, cv_folds: int | None) -> None:
    if not isinstance(cross_fit, bool):
        raise ConfigError("cross_fit must be a boolean.")
    if cv_folds is not None and not cross_fit:
        raise ConfigError("cv_folds requires cross_fit=True or DML.")


@dataclass(frozen=True, kw_only=True)
class DMLEngineSpec(_RegressionSpec):
    """Robinson partialling with fold-local regression and embargoed folds."""

    kind = "dml"
    dml_cutoff_days: float | None = None
    dml_n_harmonics: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            self.dml_cutoff_days is not None
            and _number("dml_cutoff_days", self.dml_cutoff_days) <= 0
        ):
            raise ConfigError("dml_cutoff_days must be positive.")
        _integer("dml_n_harmonics", self.dml_n_harmonics)


@dataclass(frozen=True, kw_only=True)
class ICNEngineSpec(EngineSpec):
    """Chronos inference. The default selects in-context normalisation explicitly."""

    kind = "icn"
    backend: str = "chronos"
    chronos_mode: Literal["icn", "deweather"] = "icn"
    log_transform: bool | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.model_config and ({"estimator", "pipeline"} & self.model_config.keys()):
            raise ConfigError("Pass live estimator and pipeline via the runtime model_config.")
        if self.backend not in ("icn", "chronos", "chronos-2", "chronos-3"):
            raise ConfigError(f"Invalid ICN backend {self.backend!r}.")
        if self.chronos_mode not in ("icn", "deweather"):
            raise ConfigError("Invalid chronos_mode.")
        if self.paired and self.chronos_mode != "icn":
            raise ConfigError("paired=True requires chronos_mode='icn'.")
        if self.log_transform is not None and not isinstance(self.log_transform, bool):
            raise ConfigError("log_transform must be a boolean.")
        if (
            self.model_config
            and self.model_config.get("method", self.chronos_mode) != self.chronos_mode
        ):
            raise ConfigError("model_config.method conflicts with chronos_mode.")


@dataclass(frozen=True, kw_only=True)
class WorldModelEngineSpec(_IntegratedEngineSpec):
    """Joint latent world model with optional blocked cross-fitting."""

    kind = "world_model"
    backend: str = "world_model"
    cross_fit: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.backend != "world_model":
            raise ConfigError("WorldModelEngineSpec requires backend='world_model'.")
        _check_folds(self.cross_fit, self.cv_folds)
        # Exact quantiles depend on the fitted coordinate order and species count.
        # The world-model adapter checks them against the actual fit.
        if (
            self.method in ("exact", "fast", "quantized")
            and (self.model_config or {}).get("backend") == "torch"
        ):
            raise ConfigError("World-model exact integration is unavailable with torch.")
        if self.n_samples == 1 and self.method == "mc":
            raise ConfigError("World-model Monte Carlo needs at least two draws.")


_ENGINES = (TreeEngineSpec, DMLEngineSpec, ICNEngineSpec, WorldModelEngineSpec)
