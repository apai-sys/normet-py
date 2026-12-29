"""Grid alignment, chemistry, time isolation and optional xarray interchange."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import normet as nm
from normet.core import AtmosphericDataset, CausalMetSchema
from normet.core.exceptions import ConfigError, DataError

NO2 = {"NO2": "ug_m3"}


@pytest.fixture
def panel() -> AtmosphericDataset:
    dates = pd.date_range("2024-10-27", periods=3, freq="h", tz="Europe/London")
    # One missing pair (A, first hour), one observed pair with missing NO2.
    frame = pd.DataFrame(
        {
            "station": ["B", "B", "B", "A", "A"],
            "obs_time": dates.take([0, 1, 2, 1, 2]),
            "NO2": pd.array([12, pd.NA, 1000, 4, 2000], dtype="Int64"),
            "ws": [1, 2, 5, 3, 6],
            "fp_N": [0.1, 0.2, 0.3, 0.4, np.nan],
            "fp_E": [0.9, 0.8, 0.7, 0.6, 0.5],
            "AOD": [0.5, np.nan, 0.8, 0.6, 0.7],
        }
    )
    meta = pd.DataFrame(
        {
            "station": ["A", "B"],
            "lat": [52.0, 51.0],
            "lon": [0.3, -0.2],
            "elevation_m": [123.0, np.nan],
            "site_type": ["rural", "urban"],
        }
    )
    return AtmosphericDataset.from_panel_df(
        frame,
        site_col="station",
        time_col="obs_time",
        species_units=NO2,
        met_cols=["ws"],
        footprint_cols=["fp_N", "fp_E"],
        vertical_cols=["AOD"],
        schema=CausalMetSchema(local_dispersion=("ws",), transport_footprints=("fp_N", "fp_E")),
        site_meta=meta,
    )


def test_single_site_public_exports_and_round_trip():
    from normet.core.dataset import AtmosphericDataset as Dataset

    assert Dataset is AtmosphericDataset is nm.AtmosphericDataset
    frame = nm.datasets.load_my1().iloc[:48]
    ds = Dataset.from_normet_df(frame, site="MY1", species_units=NO2, met_cols=["ws", "temp"])
    assert ds.sites == ("MY1",)
    assert ds.times.tz is not None and str(ds.times.tz) == "UTC"
    assert ds.species["NO2"].shape == (48, 1)
    assert ds.schema.inferred and ds.schema.feedback_prone == ("temp",)
    assert ds.site_meta.columns.tolist() == ["lat", "lon", "elevation_m", "site_type"]
    assert ds.site_meta.isna().all().all()
    assert ds.footprints is ds.vertical_or_column is None
    expected = frame[["date", "NO2", "ws", "temp"]].assign(date=frame.date.dt.tz_localize("UTC"))
    pd.testing.assert_frame_equal(ds.to_site_frame("MY1"), expected)
    other = Dataset.from_normet_df(
        expected.set_index("date").assign(site="MY1"), species_units=NO2, met_cols=["ws", "temp"]
    )
    pd.testing.assert_frame_equal(other.to_site_frame("MY1"), expected)


def test_sparse_panel_masks_and_site_order(panel):
    assert panel.sites == ("B", "A")
    assert panel.site_meta.index.tolist() == ["B", "A"]
    assert not panel.schema.inferred
    assert panel.region_names == ("fp_N", "fp_E")
    assert panel.footprints.shape == (3, 2, 2)
    np.testing.assert_equal(panel.species["NO2"], [[12, np.nan], [np.nan, 4], [1000, 2000]])
    np.testing.assert_equal(panel.met["ws"], [[1, np.nan], [2, 3], [5, 6]])
    np.testing.assert_equal(panel.footprints[0, 1], [np.nan, np.nan])
    assert np.isnan(panel.vertical_or_column["AOD"][0, 1])
    ds = panel.select_sites(["A", "B"])
    assert ds.sites == ("A", "B")
    assert ds.site_meta.site_type.tolist() == ["rural", "urban"]
    np.testing.assert_equal(ds.footprints, panel.footprints[:, ::-1, :])
    pd.testing.assert_frame_equal(ds.to_site_frame("A"), panel.to_site_frame("A"))
    ds = ds.select_sites(["A"])
    assert ds.footprints.shape == (3, 1, 2)
    np.testing.assert_equal(ds.to_site_frame("A")["fp_E"].values, [np.nan, 0.6, 0.5])
    np.testing.assert_equal(ds.vertical_or_column["AOD"][:, 0], [np.nan, 0.6, 0.7])
    ds.species["NO2"][1, 0] = 999
    assert panel.species["NO2"][1, 1] == 4


def test_half_open_dst_windows_are_disjoint(panel):
    first = panel.slice_time(end="2024-10-27T01:00:00+01:00")
    second = panel.slice_time("2024-10-27T01:00+01:00", "2024-10-27T01:00Z")
    last = panel.slice_time("2024-10-27 01:00")
    assert len(first.times) == len(second.times) == len(last.times) == 1
    assert first.times.append([second.times, last.times]).equals(panel.times)
    assert second.times[0] == pd.Timestamp("2024-10-27 00:00Z")
    for data in [
        second.species["NO2"],
        second.met["ws"],
        second.footprints,
        second.vertical_or_column["AOD"],
    ]:
        assert data.shape[:2] == (1, 2)
    np.testing.assert_equal(second.species["NO2"], [[np.nan, 4]])
    assert not panel.slice_time(panel.times[1], panel.times[1]).times.size
    assert panel.slice_time(end="2024-10-26").times.empty
    with pytest.raises(ConfigError):
        panel.slice_time(panel.times[-1], panel.times[0])
    with pytest.raises(DataError):
        panel.slice_time(end="NaT")


def test_subsecond_boundary_and_future_perturbations(panel):
    # A seconds-resolution DatetimeIndex otherwise rounds search keys down.
    ds = replace(panel, times=panel.times.as_unit("s"))
    cutoff = panel.times[1] + pd.Timedelta(1, "ns")
    past = ds.slice_time(end=cutoff)
    future = ds.slice_time(start=cutoff)
    assert past.times.equals(panel.times[:2])
    assert future.times.equals(panel.times[2:])
    for array in (ds.species["NO2"], ds.met["ws"], ds.footprints, ds.vertical_or_column["AOD"]):
        array[-1] = 9e8
    for site in ds.sites:
        pd.testing.assert_frame_equal(
            past.to_site_frame(site), ds.slice_time(end=cutoff).to_site_frame(site)
        )
        pd.testing.assert_frame_equal(past.to_site_frame(site), panel.to_site_frame(site).iloc[:2])


def test_spring_transition_and_offset_bounds():
    frame = pd.DataFrame(
        {
            "date": ["2024-03-31T00:59:59Z", "2024-03-31T02:00:00+01:00"],
            "NO2": [1, 2],
        }
    )
    ds = AtmosphericDataset.from_normet_df(frame, species_units=NO2)
    assert ds.times[1] - ds.times[0] == pd.Timedelta(seconds=1)
    np.testing.assert_equal(ds.slice_time(end=frame.date[1]).species["NO2"], [[1.0]])
    with pytest.raises(DataError):
        ds.slice_time(end="2024-03-31 02:00 BST")


@pytest.mark.parametrize(
    "dates",
    [
        ["2024-01-02", "2024-01-01"],
        ["2024-01-01", "2024-01-01"],
        ["2024-10-27T01:30+01:00", "2024-10-27T00:30Z"],
        ["2024-01-01", None],
        ["broken", "2024-01-02"],
        [1, 2],
    ],
)
def test_reject_bad_time_without_sorting(dates):
    df = pd.DataFrame({"date": dates, "NO2": [5, 7]})
    with pytest.raises(DataError):
        AtmosphericDataset.from_normet_df(df, species_units=NO2)
    df["site"] = "A"
    interleaved = pd.concat([df.iloc[:1], df.iloc[:1].assign(site="B"), df.iloc[1:]])
    with pytest.raises(DataError):
        AtmosphericDataset.from_panel_df(interleaved, species_units=NO2)


@pytest.mark.parametrize(
    "change,exception",
    [
        ({"species_units": {"NO2": "mg_m3"}}, ConfigError),
        ({"species_units": {}}, ConfigError),
        ({"species_units": {**NO2, "O3": "ppb"}}, ConfigError),
        ({"schema": CausalMetSchema(feedback_prone=("t2m",))}, ConfigError),
        ({"schema": CausalMetSchema(exogenous_synoptic=("NO2",))}, ConfigError),
        ({"species": {"NO2": np.ones((2, 3))}}, DataError),
        ({"met": {"ws": np.ones(3)}}, DataError),
        ({"met": {"ws": np.full((3, 2), np.inf)}}, DataError),
        ({"footprints": np.zeros((3, 2, 1))}, DataError),
        ({"footprints": None}, ConfigError),
        ({"region_names": ("fp_N", "fp_N")}, ConfigError),
        ({"vertical_or_column": {"ws": np.ones((3, 2))}}, ConfigError),
        ({"vertical_or_column": {"AOD": np.ones((2, 3, 1))}}, DataError),
        ({"site_meta": pd.DataFrame(index=["B", "B"])}, DataError),
        ({"sites": ("B", "B")}, ConfigError),
        ({"times": pd.DatetimeIndex(["2022-01-02", "2022-01-01", "2022-01-03"])}, DataError),
    ],
)
def test_constructor_checks_all_axes(panel, change, exception):
    with pytest.raises(exception):
        replace(panel, **change)


def test_frame_contract_errors(panel):
    frame = panel.to_site_frame("B").assign(site=["B", "A", "B"])
    with pytest.raises(DataError, match="from_panel_df"):
        AtmosphericDataset.from_normet_df(frame, species_units=NO2)
    with pytest.raises(ConfigError, match="Duplicate"):
        AtmosphericDataset.from_panel_df(frame, species_units=NO2, met_cols=["NO2"])
    with pytest.raises(DataError, match="Missing"):
        AtmosphericDataset.from_panel_df(frame, species_units=NO2, met_cols=["nonexistent"])
    with pytest.raises(DataError):
        AtmosphericDataset.from_panel_df(frame.assign(site=None), species_units=NO2)
    for sites in ([], ["A", "A"], ["Z"]):
        with pytest.raises(ConfigError):
            panel.select_sites(sites)
    with pytest.raises(ConfigError):
        panel.to_site_frame("Z")


def test_invalid_site_and_observation_types(panel):
    df = panel.to_site_frame("B")
    with pytest.raises(ConfigError):
        AtmosphericDataset.from_normet_df(df, species_units=None)
    with pytest.raises(ConfigError):
        AtmosphericDataset.from_normet_df(df, site=["B", "B", "A"], species_units=NO2)
    with pytest.raises(DataError):
        AtmosphericDataset.from_normet_df(df.assign(site=pd.NA), site="B", species_units=NO2)
    with pytest.raises(DataError):
        AtmosphericDataset.from_normet_df(
            df.assign(site="B")[["site", "site", "NO2", "date"]], species_units=NO2
        )
    for invalid in (df.date, df.date.dt.tz_localize(None), [1j, 2, 3]):
        with pytest.raises(DataError):
            AtmosphericDataset.from_normet_df(df.assign(NO2=invalid), species_units=NO2)


def test_molar_closure_mass_mole_fraction_and_identity():
    # Three independent encodings of the same concentration.
    t = np.array([273.15, 298.15, 310.0, 288.0])
    p = np.array([101325.0, 99100.0, 94000.0, 99800.0])
    mol = np.array([1e-6, 2e-6, 0.0, np.nan])
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020", periods=4),
            "T": t,
            "P": p,
            "NO2": mol * 46.0055 * 1e6,
            "O3": mol * 1e9 * t * (6.02214076e23 * 1.380649e-23) / p,
            "NO": mol,
        }
    )
    units = {**NO2, "O3": "ppb", "NO": "mol_m3"}
    ds = AtmosphericDataset.from_normet_df(frame, species_units=units, met_cols=["T", "P"])
    out = ds.to_molar(temperature_k="T", pressure_pa="P")
    assert out.species_units == dict.fromkeys(units, "mol_m3")
    for name, values in out.species.items():
        np.testing.assert_allclose(values[:, 0], mol, atol=0, rtol=1e-14)
        np.testing.assert_equal(out.to_molar(name), values)
    assert ds.species_units == units
    np.testing.assert_equal(ds.to_molar("NO2"), out.species["NO2"])
    t[1] = np.nan
    ozone = ds.to_molar("O3", temperature_k=t[:, None], pressure_pa=p[:, None])
    np.testing.assert_allclose(ozone[:, 0], [1e-6, np.nan, 0.0, np.nan], atol=0, rtol=1e-14)
    assert ds.to_molar("O3", temperature_k=273.15, pressure_pa=101325)[0, 0] == pytest.approx(
        1e-6, abs=1e-20, rel=1e-14
    )


def test_molar_rejects_unsupported_or_missing_inputs(panel):
    gas = replace(panel, species_units={"NO2": "ppb"})
    with pytest.raises(ConfigError, match="temperature_k"):
        gas.to_molar()
    with pytest.raises(ConfigError, match="pressure_pa"):
        gas.to_molar(temperature_k=280)
    with pytest.raises(ConfigError, match="Unknown met"):
        gas.to_molar(temperature_k="t2m", pressure_pa=101325)
    for value in (0.0, -10.0, np.nan, np.inf, np.ones(3)):
        with pytest.raises(DataError):
            gas.to_molar(temperature_k=290, pressure_pa=value)
    with pytest.raises(ConfigError, match="Only ppb"):
        panel.to_molar(temperature_k=280)
    other = replace(panel, species={"X": panel.species["NO2"]}, species_units={"X": "ug_m3"})
    for masses in ({}, {"X": 0}, {"X": np.inf}, {"NO2": 46.0055}):
        with pytest.raises(ConfigError):
            other.to_molar(molar_masses=masses)
    np.testing.assert_allclose(
        other.to_molar("X", molar_masses={"X": 12.0}),
        panel.species["NO2"] * 1e-6 / 12.0,
        rtol=1e-14,
        atol=0,
    )


def test_molar_precision_overflow_and_unit_revalidation(panel):
    np.testing.assert_allclose(
        panel.to_molar("NO2", molar_masses={"NO2": np.float32(48)}),
        panel.species["NO2"] / 48_000_000,
        rtol=1e-15,
        atol=0,
    )
    for mass in (1e-320, 1e-313):
        with pytest.raises(DataError):
            panel.to_molar("NO2", molar_masses={"NO2": mass})
    panel.species_units["NO2"] = "ppm"
    with pytest.raises(ConfigError, match="Invalid unit"):
        panel.to_molar("NO2")


def test_nullable_arrays_and_masks_in_gas_state(panel):
    values = np.array([[pd.NA, 2], [None, 4], [5, 6]], dtype=object)
    gas = replace(panel, species={"NO2": values}, species_units={"NO2": "ppb"})
    pressure = np.ma.array(np.full((3, 2), 101325), mask=False)
    pressure.mask[2, 1] = True
    converted = gas.to_molar(temperature_k=np.array(298.15), pressure_pa=pressure)
    np.testing.assert_equal(
        np.isnan(converted.species["NO2"]), [[True, False], [True, False], [False, True]]
    )
    np.testing.assert_equal(converted.footprints, panel.footprints)


def test_masked_integer_data_and_profiles(panel):
    values = np.ma.array(np.arange(12).reshape(3, 2, 2), mask=False)
    values.mask[1, 1, 0] = True
    ds = replace(
        panel,
        vertical_or_column={"lidar": values},
        footprints=values,
        species={"NO2": values[:, :, 0]},
    )
    assert np.isnan(ds.to_molar("NO2")[1, 1])
    assert np.isnan(ds.footprints[1, 1, 0])
    df = ds.slice_time(panel.times[1]).select_sites(["A"]).to_site_frame("A")
    np.testing.assert_equal(df["lidar[0]"].values, [np.nan, 10])
    np.testing.assert_equal(df["lidar[1]"].values, [7, 11])


def test_xarray_round_trip_and_validation(panel):
    xr = pytest.importorskip("xarray")
    ds = replace(
        panel, vertical_or_column={**panel.vertical_or_column, "profile": panel.footprints}
    )
    data = ds.to_xarray()
    assert isinstance(data, xr.Dataset)
    assert data.NO2.attrs["units"] == "ug_m3"
    assert data.time.attrs["timezone"] == "UTC"
    assert data.footprints.dims == ("time", "site", "region")
    assert data.profile.dims == ("time", "site", "profile_level")
    restored = AtmosphericDataset.from_xarray(data)
    pd.testing.assert_frame_equal(restored.site_meta, ds.site_meta)
    assert restored.schema == ds.schema
    assert restored.species_units == ds.species_units
    assert restored.region_names == ds.region_names
    for site in ds.sites:
        pd.testing.assert_frame_equal(restored.to_site_frame(site), ds.to_site_frame(site))
    with pytest.raises(DataError, match="strictly increasing"):
        AtmosphericDataset.from_xarray(data.isel(time=[1, 1]))
    with pytest.raises(DataError, match="dimensions"):
        AtmosphericDataset.from_xarray(data.assign(NO2=data.NO2.transpose()))
    with pytest.raises(DataError, match="footprints"):
        AtmosphericDataset.from_xarray(data.drop_vars("region"))
    data.NO2.attrs.pop("units")
    with pytest.raises(ConfigError, match="unit"):
        AtmosphericDataset.from_xarray(data)


def test_xarray_is_lazy_and_optional():
    script = textwrap.dedent("""
        import sys
        import normet as nm
        ds = nm.AtmosphericDataset.from_normet_df(
            nm.datasets.load_my1().head(), species_units={"NO2": "ug_m3"}
        )
        assert 'xarray' not in sys.modules
        sys.modules['xarray'] = None
        assert ds.to_molar('NO2').shape == (5, 1)
        for call in (ds.to_xarray, lambda: nm.AtmosphericDataset.from_xarray(None)):
            try:
                call()
            except ImportError as exc:
                assert 'optional' in str(exc) and 'xarray' in str(exc)
            else:
                raise AssertionError("missing xarray did not raise")
    """)
    subprocess.run([sys.executable, "-c", script], check=True)


def test_xarray_single_site_without_optional_fields():
    pytest.importorskip("xarray")
    ds = AtmosphericDataset.from_normet_df(
        nm.datasets.load_my1().head(), species_units=NO2, site="MY1", met_cols=["ws"]
    )
    encoded = ds.to_xarray()
    restored = AtmosphericDataset.from_xarray(encoded)
    assert restored.schema.inferred
    assert restored.footprints is restored.vertical_or_column is None
    encoded.NO2.values[0, 0] = 0
    pd.testing.assert_frame_equal(ds.to_site_frame("MY1"), restored.to_site_frame("MY1"))
    with pytest.raises(DataError, match="coordinate"):
        AtmosphericDataset.from_xarray(encoded.drop_vars("site"))
    encoded.time.attrs["timezone"] = "Europe/London"
    with pytest.raises(DataError, match="UTC"):
        AtmosphericDataset.from_xarray(encoded)


def test_date_col_alias_conflict_and_real_scm_panel():
    scm = nm.datasets.load_scm()
    ds = AtmosphericDataset.from_panel_df(
        scm,
        date_col="date",
        site_col="code",
        species_units={"NO2_obs": "ug_m3", "NO2_dw": "ug_m3"},
    )
    assert len(ds.sites) == scm["code"].nunique()
    assert ds.species["NO2_obs"].shape == (len(ds.times), len(ds.sites))
    # Legacy time_col alias gives an identical dataset.
    ds_alias = AtmosphericDataset.from_panel_df(
        scm,
        time_col="date",
        site_col="code",
        species_units={"NO2_obs": "ug_m3", "NO2_dw": "ug_m3"},
    )
    pd.testing.assert_frame_equal(
        ds.to_site_frame(ds.sites[0]), ds_alias.to_site_frame(ds.sites[0])
    )
    # Single-site from_normet_df also accepts date_col.
    my1 = nm.datasets.load_my1().head(12).rename(columns={"date": "timestamp"})
    ds_single = AtmosphericDataset.from_normet_df(
        my1, date_col="timestamp", site="MY1", species_units=NO2, met_cols=["ws"]
    )
    assert ds_single.species["NO2"].shape == (12, 1)
    # Conflicting date_col and time_col fail explicitly instead of silently ignoring one.
    with pytest.raises(ConfigError, match="date_col"):
        AtmosphericDataset.from_panel_df(
            scm,
            date_col="date",
            time_col="other",
            site_col="code",
            species_units={"NO2_obs": "ug_m3"},
        )
    with pytest.raises(ConfigError, match="date_col"):
        AtmosphericDataset.from_normet_df(
            my1, date_col="timestamp", time_col="date", species_units=NO2
        )
