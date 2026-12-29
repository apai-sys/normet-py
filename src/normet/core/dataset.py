"""Labelled atmospheric observations on a common UTC time and site grid."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, overload

import numpy as np
import pandas as pd

from .exceptions import ConfigError, DataError
from .specs import CausalMetSchema, _names

__all__ = ["AtmosphericDataset"]

# g/mol. Keep the O3, NO2 and NO conventions of normalise_ox_invariant.
_MASSES = {
    "O3": 48.0,
    "NO2": 46.0055,
    "NO": 30.0061,
    "CO": 28.0101,
    "SO2": 64.066,
    "NO3": 62.0049,
    "HNO3": 63.01284,
    "NH3": 17.03052,
    "NH4": 18.03846,
    "SO4": 96.0626,
}
_R = 8.31446261815324  # J/(mol K)
_State = float | np.ndarray | str
_META = ("lat", "lon", "elevation_m", "site_type")
_GRID = ("time", "site")


def _resolve_time_col(date_col: str | None, time_col: str | None) -> str:
    if date_col is not None and time_col is not None and date_col != time_col:
        raise ConfigError("Specify only one of date_col and time_col.")
    resolved = date_col if date_col is not None else time_col
    return "date" if resolved is None else resolved


def _utc(values: Any) -> pd.DatetimeIndex:
    """Parse offsets before comparing instants, including repeated local DST hours."""
    try:
        # searchsorted casts its key to the index resolution. A seconds index
        # would round a subsecond cutoff down and admit an earlier observation.
        parsed = pd.to_datetime(values, utc=True, format="ISO8601")
        times = pd.DatetimeIndex(parsed, name="date").as_unit("ns")
    except (TypeError, ValueError, OverflowError) as exc:
        raise DataError(
            "Invalid timestamps. Use ISO dates or timestamps with UTC offsets."
        ) from exc
    if times.hasnans:
        raise DataError("Missing timestamps (NaT) are not allowed.")
    return times


def _array(name: str, values: Any, shape: tuple[int, ...], *, profile: bool = False) -> np.ndarray:
    """Materialise a private float64 array without exposing masked backing values."""
    try:
        data = np.asanyarray(values)
        if data.dtype.kind in "cMm":
            raise DataError(f"{name} must contain real numbers.")
        if isinstance(data, np.ma.MaskedArray):
            data = np.where(data.mask, np.nan, data.data)
        if data.dtype.kind == "O":
            data = np.where(pd.isna(data), np.nan, data)
        result = np.array(data, dtype=float, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DataError(f"{name} must contain numeric observations.") from exc
    if profile and result.ndim == 3 and result.shape[2] > 0:
        shape = (*shape, result.shape[2])
    if result.shape != shape:
        raise DataError(f"{name} has shape {result.shape}, expected {shape}.")
    if np.isinf(result).any():
        raise DataError(f"{name} contains infinite values.")
    return result


def _units(
    units: Mapping[str, str], species: Mapping[str, np.ndarray] | None = None
) -> dict[str, str]:
    if not isinstance(units, Mapping) or not units:
        raise ConfigError("species_units must map at least one species to its unit.")
    if species is not None and units.keys() != species.keys():
        raise ConfigError("species_units must specify exactly one unit for each species.")
    for name, unit in units.items():
        if not isinstance(unit, str) or unit not in ("ug_m3", "ppb", "mol_m3"):
            raise ConfigError(f"Invalid unit {unit!r} for {name}. Use ug_m3, ppb or mol_m3.")
    return dict(units)


def _mass_factor(name: str, mass: float | None) -> float:
    """Convert µg/m³ to mol/m³, doing the division in double precision."""
    if isinstance(mass, (int, float, np.integer, np.floating)) and not isinstance(mass, bool):
        try:
            value = float(mass)
        except OverflowError as exc:
            raise ConfigError(f"Molar mass for {name} is out of range.") from exc
        if np.isfinite(value) and value > 0:
            return 1e-6 / value
    raise ConfigError(f"Provide a positive finite molar mass in g/mol for {name}.")


def _metadata(frame: pd.DataFrame, sites: tuple[str, ...]) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise DataError("site_meta must be a DataFrame with unique columns.")
    if "site" in frame:
        frame = frame.set_index("site")
    elif len(sites) == len(frame) == 1 and isinstance(frame.index, pd.RangeIndex):
        frame = frame.set_axis(sites)
    if not frame.index.is_unique or set(frame.index) != set(sites):
        raise DataError("site_meta must have exactly one row per site, labelled by site.")
    meta = frame.reindex(index=pd.Index(sites, name="site"))
    for key in _META:
        if key not in meta:
            meta[key] = np.nan if key != "site_type" else None
    return meta


def _xarray() -> Any:
    try:
        import xarray
    except ImportError as exc:
        raise ImportError(
            "Install the optional 'xarray' package for AtmosphericDataset conversion."
        ) from exc
    return xarray


@dataclass(eq=False)
class AtmosphericDataset:
    """Observations aligned by UTC instant and site, with NaN marking missing cells.

    Each species and meteorological field has shape (time, site). Supply one
    of ``ug_m3``, ``ppb`` or ``mol_m3`` per species. The optional footprint
    cube adds a named region axis. Each vertical or column field may have
    an additional positional level axis. Metadata are indexed by site.

    Input arrays are copied. Use the frame constructors to align sparse
    records and infer a schema when no expert schema is supplied.
    """

    times: pd.DatetimeIndex
    sites: tuple[str, ...]
    site_meta: pd.DataFrame
    species: dict[str, np.ndarray]
    species_units: dict[str, str]
    met: dict[str, np.ndarray]
    schema: CausalMetSchema
    footprints: np.ndarray | None = None
    region_names: tuple[str, ...] = ()
    vertical_or_column: dict[str, np.ndarray] | None = None

    def __post_init__(self) -> None:
        self.times = _utc(self.times)
        if not self.times.is_monotonic_increasing or not self.times.is_unique:
            raise DataError("UTC times must be strictly increasing without duplicates.")
        self.sites = _names("sites", self.sites)
        self.region_names = _names("region_names", self.region_names)
        if not self.sites:
            raise ConfigError("At least one site is required.")
        self.site_meta = _metadata(self.site_meta, self.sites)
        self.species_units = _units(self.species_units, self.species)

        vertical = self.vertical_or_column or {}
        columns = (*self.species, *self.met, *vertical, *self.region_names)
        _names("observation columns", ("date", *columns))
        if not isinstance(self.schema, CausalMetSchema):
            raise ConfigError("schema must be a CausalMetSchema.")
        if missing := set(self.schema.covariates or ()) - set(columns):
            raise ConfigError(f"Missing schema columns: {sorted(missing)}.")
        if conflicts := set(self.schema.weather).intersection(self.species):
            raise ConfigError(f"Species cannot be weather predictors: {sorted(conflicts)}.")

        shape = (len(self.times), len(self.sites))
        self.species = {k: _array(k, v, shape) for k, v in self.species.items()}
        self.met = {k: _array(k, v, shape) for k, v in self.met.items()}
        self.vertical_or_column = {
            k: _array(k, v, shape, profile=True) for k, v in vertical.items()
        } or None
        if (self.footprints is not None) != bool(self.region_names):
            raise ConfigError("Supply footprints and region_names together.")
        if self.footprints is not None:
            self.footprints = _array(
                "footprints", self.footprints, (*shape, len(self.region_names))
            )

    @classmethod
    def from_normet_df(
        cls,
        df: pd.DataFrame,
        *,
        species_units: Mapping[str, str],
        met_cols: Sequence[str] = (),
        site: str | None = None,
        site_meta: pd.DataFrame | None = None,
        schema: CausalMetSchema | None = None,
        date_col: str | None = None,
        time_col: str | None = None,
        footprint_cols: Sequence[str] = (),
        vertical_cols: Sequence[str] = (),
    ) -> AtmosphericDataset:
        """Read one station from a date column or DatetimeIndex.

        The keys of ``species_units`` select the species columns. If ``site``
        is omitted, the label comes from a constant ``site`` column or
        defaults to ``"site"``. Supply static site metadata separately.
        Pass ``date_col`` (or legacy alias ``time_col``) to select a custom
        timestamp column; defaults to ``"date"``.
        """
        resolved_date_col = _resolve_time_col(date_col, time_col)
        if site is not None:
            _names("site", (site,))
        if "site" in df:
            if (
                not df.columns.is_unique
                or df["site"].isna().any()
                or df["site"].nunique() != 1
                or (site is not None and site != df["site"].iloc[0])
            ):
                raise DataError("Expected one matching site. Use from_panel_df for multiple sites.")
        else:
            df = df.assign(site="site" if site is None else site)
        return cls.from_panel_df(
            df,
            species_units=species_units,
            met_cols=met_cols,
            site_meta=site_meta,
            schema=schema,
            date_col=resolved_date_col,
            footprint_cols=footprint_cols,
            vertical_cols=vertical_cols,
        )

    @classmethod
    def from_panel_df(
        cls,
        df: pd.DataFrame,
        *,
        species_units: Mapping[str, str],
        met_cols: Sequence[str] = (),
        site_col: str = "site",
        site_meta: pd.DataFrame | None = None,
        schema: CausalMetSchema | None = None,
        date_col: str | None = None,
        time_col: str | None = None,
        footprint_cols: Sequence[str] = (),
        vertical_cols: Sequence[str] = (),
    ) -> AtmosphericDataset:
        """Align a long panel on the union of dates, preserving first-seen site order.

        ISO dates or datetimes must increase strictly within each station.
        Naive dates denote UTC. Missing site-time pairs remain NaN, with
        no interpolation. Pass ``date_col`` (or alias ``time_col``) to select
        the timestamp column; defaults to ``"date"``.
        Each footprint column names one region. Vertical columns here are
        scalar per site and time. Use the array constructor for profiles.
        """
        resolved_date_col = _resolve_time_col(date_col, time_col)
        if df.empty or not df.columns.is_unique:
            raise DataError("Expected a non-empty frame with unique columns.")
        units = _units(species_units)
        met = _names("met_cols", met_cols)
        regions = _names("footprint_cols", footprint_cols)
        vertical = _names("vertical_cols", vertical_cols)
        _names("frame columns", (resolved_date_col, site_col, *units, *met, *regions, *vertical))
        if site_col not in df:
            raise DataError(f"Missing site column {site_col!r}.")
        if resolved_date_col in df:
            dates = _utc(df[resolved_date_col])
        elif resolved_date_col == "date" and isinstance(df.index, pd.DatetimeIndex):
            dates = _utc(df.index)
        else:
            raise DataError(f"Expected a {resolved_date_col!r} column or DatetimeIndex.")

        col, labels = pd.factorize(df[site_col], sort=False)
        if (col < 0).any():
            raise DataError("Missing site labels.")
        sites = _names("sites", tuple(labels))
        instants = pd.Series(dates)
        if (instants <= instants.groupby(col, sort=False).shift()).any():
            raise DataError("UTC times must be strictly increasing without duplicates per site.")
        times = dates.unique().sort_values()
        row = times.get_indexer(dates)

        def grid(key: str) -> np.ndarray:
            if key not in df:
                raise DataError(f"Missing observation column {key!r}.")
            out = np.full((len(times), len(sites)), np.nan)
            out[row, col] = _array(key, df[key].to_numpy(), (len(df),))
            return out

        if site_meta is None:
            site_meta = pd.DataFrame(index=sites)
        elif site_col != "site" and site_col in site_meta:
            site_meta = site_meta.set_index(site_col)
        return cls(
            times=times,
            sites=sites,
            site_meta=site_meta,
            species={key: grid(key) for key in units},
            species_units=units,
            met={key: grid(key) for key in met},
            schema=CausalMetSchema.infer_from_columns(met) if schema is None else schema,
            footprints=np.stack([grid(key) for key in regions], axis=2) if regions else None,
            region_names=regions,
            vertical_or_column={key: grid(key) for key in vertical} or None,
        )

    def _subset(self, rows: slice, sites: tuple[str, ...]) -> AtmosphericDataset:
        cols = slice(None) if sites == self.sites else pd.Index(self.sites).get_indexer(sites)
        return replace(
            self,
            times=self.times[rows],
            sites=sites,
            site_meta=self.site_meta.loc[list(sites)],
            species={k: v[rows, cols] for k, v in self.species.items()},
            met={k: v[rows, cols] for k, v in self.met.items()},
            footprints=None if self.footprints is None else self.footprints[rows, cols],
            vertical_or_column=None
            if self.vertical_or_column is None
            else {k: v[rows, cols] for k, v in self.vertical_or_column.items()},
        )

    def slice_time(
        self, start: str | pd.Timestamp | None = None, end: str | pd.Timestamp | None = None
    ) -> AtmosphericDataset:
        """Return the half-open UTC interval [start, end), without rounding or filling."""
        left = None if start is None else _utc([start])[0]
        right = None if end is None else _utc([end])[0]
        if left is not None and right is not None and left > right:
            raise ConfigError("start must not be later than end.")
        bounds = slice(
            None if left is None else self.times.searchsorted(left),
            None if right is None else self.times.searchsorted(right),
        )
        return self._subset(bounds, self.sites)

    def select_sites(self, sites: Sequence[str]) -> AtmosphericDataset:
        """Select distinct stations in the requested order, retaining the full time grid."""
        names = _names("sites", sites)
        if unknown := set(names) - set(self.sites):
            raise ConfigError(f"Unknown sites: {sorted(unknown)}.")
        return self._subset(slice(None), names)

    def to_site_frame(self, site: str) -> pd.DataFrame:
        """Return a normet frame with a UTC date column and one column per field or level."""
        if site not in self.sites:
            raise ConfigError(f"Unknown site {site!r}.")
        col = self.sites.index(site)
        fields = {**self.species, **self.met, **(self.vertical_or_column or {})}
        if self.footprints is not None:
            fields.update({k: self.footprints[:, :, i] for i, k in enumerate(self.region_names)})
        frame: dict[str, Any] = {"date": self.times}
        for name, values in fields.items():
            if values.ndim == 2:
                frame[name] = values[:, col]
            else:
                for level in range(values.shape[2]):
                    key = f"{name}[{level}]"
                    if key in fields:
                        raise ConfigError(f"Profile column {key!r} already exists.")
                    frame[key] = values[:, col, level]
        return pd.DataFrame(frame)

    def _state(self, key: str, value: _State | None) -> np.ndarray:
        if isinstance(value, str):
            if value not in self.met:
                raise ConfigError(f"Unknown met column {value!r} for {key}.")
            value = self.met[value]
        if value is None:
            raise ConfigError(f"ppb conversion requires {key}.")
        shape = (len(self.times), len(self.sites))
        data = _array(key, value, () if np.ndim(value) == 0 else shape)
        if (data <= 0).any() or (data.ndim == 0 and np.isnan(data)):
            raise DataError(f"{key} must be positive.")
        return data

    @overload
    def to_molar(
        self,
        species: str,
        *,
        molar_masses: Mapping[str, float] | None = None,
        temperature_k: _State | None = None,
        pressure_pa: _State | None = None,
    ) -> np.ndarray: ...

    @overload
    def to_molar(
        self,
        species: None = None,
        *,
        molar_masses: Mapping[str, float] | None = None,
        temperature_k: _State | None = None,
        pressure_pa: _State | None = None,
    ) -> AtmosphericDataset: ...

    def to_molar(
        self,
        species: str | None = None,
        *,
        molar_masses: Mapping[str, float] | None = None,
        temperature_k: _State | None = None,
        pressure_pa: _State | None = None,
    ) -> AtmosphericDataset | np.ndarray:
        """Return mol/m³ for one species, or a converted dataset when omitted.

        For mass concentrations supply unknown or overriding molar masses in
        g/mol, keyed by species. For ppb mole fractions supply both absolute
        temperature (K) and pressure (Pa) as constants, (time, site) arrays
        or names in ``met``. Use the pressure appropriate to the reported
        mole fraction. Missing inputs propagate cell by cell.
        """
        if species is not None and species not in self.species:
            raise ConfigError(f"Unknown species {species!r}.")
        units = _units(self.species_units, self.species)
        names = tuple(self.species) if species is None else (species,)
        masses = molar_masses if molar_masses is not None else {}
        if unused := set(masses) - {k for k in names if units[k] == "ug_m3"}:
            raise ConfigError(f"Unused molar masses: {unused}.")
        if any(units[k] == "ppb" for k in names):
            temperature = self._state("temperature_k", temperature_k)
            pressure = self._state("pressure_pa", pressure_pa)
            with np.errstate(over="ignore"):
                factor = (1e-9 / _R) * pressure / temperature
        elif temperature_k is not None or pressure_pa is not None:
            raise ConfigError("Only ppb conversion uses temperature_k and pressure_pa.")

        converted: dict[str, np.ndarray] = {}
        for name in names:
            values = self.species[name]
            unit = units[name]
            scale: float | np.ndarray
            if unit == "ug_m3":
                scale = _mass_factor(name, masses.get(name, _MASSES.get(name.upper())))
            elif unit == "ppb":
                scale = factor
            else:
                converted[name] = values.copy()
                continue
            if np.isinf(scale).any():
                raise DataError(f"Non-finite molar conversion factor for {name}.")
            try:
                with np.errstate(over="raise"):
                    converted[name] = values * scale
            except FloatingPointError as exc:
                raise DataError(f"Molar concentration overflow for {name}.") from exc
        if species is not None:
            return converted[species]
        return replace(self, species=converted, species_units=dict.fromkeys(names, "mol_m3"))

    def to_xarray(self) -> Any:
        """Export to an optional xarray Dataset with UTC datetime64 and labelled dimensions.

        Site metadata are site coordinates. Data variables retain their names,
        with roles and species units in attributes. The schema is JSON.
        """
        xr = _xarray()
        units = _units(self.species_units, self.species)
        groups = {
            "species": self.species,
            "met": self.met,
            "vertical_or_column": self.vertical_or_column or {},
        }
        profiles = [f"{k}_level" for k, v in groups["vertical_or_column"].items() if v.ndim == 3]
        _names(
            "xarray names",
            (
                *_GRID,
                "region",
                "footprints",
                *profiles,
                *self.site_meta,
                *(key for group in groups.values() for key in group),
            ),
        )
        coords: dict[str, Any] = {
            "time": ("time", self.times.tz_localize(None).to_numpy(), {"timezone": "UTC"}),
            "site": list(self.sites),
            **{str(k): ("site", v.to_numpy(copy=True)) for k, v in self.site_meta.items()},
        }
        variables: dict[str, Any] = {}
        for role, fields in groups.items():
            for name, values in fields.items():
                attrs = {"role": role}
                if role == "species":
                    attrs["units"] = units[name]
                dims = _GRID if values.ndim == 2 else (*_GRID, f"{name}_level")
                variables[name] = (dims, values.copy(), attrs)
        if self.footprints is not None:
            coords["region"] = list(self.region_names)
            variables["footprints"] = ((*_GRID, "region"), self.footprints.copy())
        return xr.Dataset(variables, coords=coords, attrs={"schema": self.schema.to_json()})

    @classmethod
    def from_xarray(cls, dataset: Any) -> AtmosphericDataset:
        """Import a dataset in the layout of :meth:`to_xarray`, checking dimension order."""
        xr = _xarray()
        if not isinstance(dataset, xr.Dataset):
            raise DataError("Expected an xarray.Dataset.")
        for axis in _GRID:
            if axis not in dataset.coords or dataset[axis].dims != (axis,):
                raise DataError(f"Missing or invalid {axis} coordinate.")
        if dataset["time"].attrs.get("timezone") != "UTC":
            raise DataError("Expected an explicitly UTC time coordinate.")
        sites = tuple(dataset["site"].values)
        meta = {}
        for name, coord in dataset.coords.items():
            if name in (*_GRID, "region"):
                continue
            if coord.dims != ("site",):
                raise DataError(f"Unexpected coordinate {name!r}.")
            meta[name] = coord.values

        regions: tuple[str, ...] = ()
        footprints = None
        if "footprints" in dataset.data_vars or "region" in dataset.coords:
            if (
                "footprints" not in dataset.data_vars
                or dataset["footprints"].dims != (*_GRID, "region")
                or "region" not in dataset.coords
                or dataset["region"].dims != ("region",)
            ):
                raise DataError("Expected footprints with time, site and region coordinates.")
            footprints = dataset["footprints"].values
            regions = tuple(dataset["region"].values)

        groups: dict[str, dict[str, np.ndarray]] = {
            "species": {},
            "met": {},
            "vertical_or_column": {},
        }
        units = {}
        for name, variable in dataset.data_vars.items():
            if name == "footprints":
                continue
            role = variable.attrs.get("role")
            if not isinstance(role, str) or role not in groups:
                raise ConfigError(f"Unknown or absent role for {name!r}.")
            profile = role == "vertical_or_column" and variable.dims == (*_GRID, f"{name}_level")
            if not profile and variable.dims != _GRID:
                raise DataError(f"Invalid dimensions for {name!r}.")
            groups[role][name] = variable.values
            if role == "species":
                units[name] = variable.attrs.get("units")
        return cls(
            times=dataset["time"].to_index(),
            sites=sites,
            site_meta=pd.DataFrame(meta, index=sites),
            species=groups["species"],
            species_units=units,
            met=groups["met"],
            schema=CausalMetSchema.from_json(dataset.attrs.get("schema")),
            footprints=footprints,
            region_names=regions,
            vertical_or_column=groups["vertical_or_column"] or None,
        )
