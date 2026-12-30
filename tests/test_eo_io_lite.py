"""Local ERA5 and profiler fixtures, including the real feedback and EIV consumers."""

from __future__ import annotations

import socket
import sys

import numpy as np
import pandas as pd
import pytest

import normet as nm
from normet.core.exceptions import ConfigError, DataError


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("Unexpected network access")

    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(socket.socket, "connect", deny)


def _era5(n=24, start="2024-01-01"):
    xr = pytest.importorskip("xarray")
    rng = np.random.default_rng(101)
    times = pd.date_range(start, periods=n, freq="h")
    dims = ("pressure_level", "valid_time")
    z = np.array([[1450], [5550]]) + 50 * rng.normal(size=(2, n))
    pl = xr.Dataset(
        {
            "z": (dims, z * 9.80665, {"units": "m**2 s**-2"}),
            "u": (dims, rng.normal(size=(2, n)), {"units": "m s**-1"}),
            "v": (dims, rng.normal(size=(2, n)), {"units": "m/s"}),
            "w": (dims, rng.normal(size=(2, n)), {"units": "Pa s**-1"}),
        },
        coords={"valid_time": times, "pressure_level": [850, 500]},
    )
    flux = np.where((times.hour > 6) & (times.hour < 18), 600, 0)
    sl = xr.Dataset({"ssrdc": ("time", flux * 3600, {"units": "J m**-2"})}, coords={"time": times})
    return pl, sl


def test_native_units_pressure_order_and_utc_join():
    pl, sl = _era5()
    assert nm.io.ERA5_SYNOPTIC_LEVELS_DEFAULT == (500, 850)
    frame = nm.io.parse_era5_synoptic_dataset(pl, sl.isel(time=slice(None, None, -1)))
    assert str(frame.date.dt.tz) == "UTC"
    assert frame.date.is_monotonic_increasing
    assert tuple(frame.columns[1:]) == nm.io.build_exogenous_synoptic_schema().exogenous_synoptic
    for level in (500, 850):
        for var in "zuvw":
            expected = pl[var].sel(pressure_level=level).values
            np.testing.assert_allclose(
                frame[f"{var}{level}"], expected / 9.80665 if var == "z" else expected
            )
    np.testing.assert_array_equal(frame.ssrdc, sl.ssrdc.values / 3600)
    # Missing hours do not lengthen the accumulation interval.
    subset = nm.io.parse_era5_synoptic_dataset(
        pl.isel(valid_time=[0, 12]), sl.isel(time=[0, 12]), accumulation_seconds=7200
    )
    assert subset.ssrdc.tolist() == [0, 300]


def test_combined_already_converted_and_pressure_pa():
    pl, sl = _era5()
    pl = pl.rename(pressure_level="level").assign_coords(
        level=("level", [85000, 50000], {"units": "Pa"})
    )
    pl.z.attrs["units"] = "m"
    pl["ssrdc"] = sl.ssrdc.rename(time="valid_time")
    pl.ssrdc.attrs["units"] = "W m-2"
    pl["u"][0, 2] = np.nan
    out = nm.io.parse_era5_synoptic_dataset(pl, levels=(850,))
    np.testing.assert_array_equal(out.z850, pl.z[0])
    np.testing.assert_array_equal(out.ssrdc, sl.ssrdc)
    assert np.isnan(out.u850[2])
    assert "z500" not in out
    roles = nm.io.build_exogenous_synoptic_schema(levels=(850,), feedback_prone=("ssrd", "blh"))
    assert roles.feedback_prone == ("ssrd", "blh")
    assert tuple(out.columns[1:]) == roles.exogenous_synoptic


def test_missing_ambiguous_or_unsafe_era5_fields():
    pl, sl = _era5()
    parse = nm.io.parse_era5_synoptic_dataset
    with pytest.raises(DataError, match="timestamps differ"):
        parse(pl, sl.isel(time=slice(1, None)))
    with pytest.raises(DataError, match="unique UTC"):
        parse(pl, sl.isel(time=[0, 0]))
    with pytest.raises(DataError, match="500 hPa"):
        parse(pl.sel(pressure_level=[850]), sl)
    with pytest.raises(DataError, match="ssrdc"):
        parse(pl, sl.rename(ssrdc="ssrd"))
    with pytest.raises(DataError, match="Missing ERA5 w"):
        parse(pl.drop_vars("w"), sl)
    with pytest.raises(DataError, match="one value"):
        parse(pl.expand_dims(member=[0, 1]), sl)
    with pytest.raises(ConfigError, match="accumulation"):
        parse(pl, sl, accumulation_seconds=0)
    for levels in ((), (500, 500), (925,)):
        with pytest.raises(ConfigError, match="levels"):
            nm.io.build_exogenous_synoptic_schema(levels=levels)
    with pytest.raises(ConfigError, match="conflicts"):
        nm.io.build_exogenous_synoptic_schema(feedback_prone=("ssrdc",))
    for field, unit in [(pl.w, "m/s"), (pl.z, "K"), (sl.ssrdc, "kWh")]:
        old = field.attrs["units"]
        field.attrs["units"] = unit
        with pytest.raises(DataError, match="units"):
            parse(pl, sl)
        field.attrs["units"] = old


def test_quarter_degree_grid_and_cyclic_longitude():
    pl, sl = _era5()
    pl = pl.expand_dims(latitude=[53.5, 53.25], longitude=[357.75, 358.0]).copy(deep=True)
    sl = sl.expand_dims(lat=[53.5, 53.25], lon=[-2.25, -2.0])
    pl.z.values[1, 0] *= 2
    parse = nm.io.parse_era5_synoptic_dataset
    with pytest.raises(ConfigError, match="lat and lon"):
        parse(pl, sl)
    out = parse(pl, sl, lat=53.26, lon=-2.24)
    np.testing.assert_allclose(out.z850, pl.z.values[1, 0, 0] / 9.80665)
    with pytest.raises(DataError, match="outside"):
        parse(pl, sl, lat=0, lon=-2.24)
    with pytest.raises(DataError, match="points differ"):
        parse(pl.isel(latitude=0, longitude=0), sl.isel(lat=1, lon=0))


def test_cds_monthly_requests_and_local_netcdf(monkeypatch):
    pytest.importorskip("netCDF4")
    pytest.importorskip("xarray")
    monkeypatch.setitem(sys.modules, "cdsapi", None)

    class LocalCDS:
        def __init__(self):
            self.requests = []

        def retrieve(self, dataset, request, target):
            self.requests.append((dataset, request))
            assert request["year"] == ["2024"]
            assert request["data_format"] == "netcdf"
            assert request["download_format"] == "unarchived"
            assert request["time"] == [f"{i:02d}:00" for i in range(24)]
            assert request["area"] == [53.5, -2.25, 53.5, -2.25]
            day = request["day"][0]
            pl, sl = _era5(24 * len(request["day"]), start=f"2024-{request['month'][0]}-{day}")
            if dataset == "reanalysis-era5-pressure-levels":
                assert request["pressure_level"] == ["500", "850"]
                assert request["variable"] == [
                    "geopotential",
                    "u_component_of_wind",
                    "v_component_of_wind",
                    "vertical_velocity",
                ]
                data = pl
            else:
                assert dataset == "reanalysis-era5-single-levels"
                assert "pressure_level" not in request
                assert request["variable"] == ["surface_solar_radiation_downward_clear_sky"]
                data = sl
            data.expand_dims(latitude=[53.5], longitude=[357.75]).to_netcdf(
                target, engine="netcdf4"
            )

    client = LocalCDS()
    out = nm.io.fetch_era5_synoptic(
        sites={"MAN": (53.48, -2.24)}, date_from="2024-02-28", date_to="2024-03-01", client=client
    )
    assert [r["day"] for _, r in client.requests] == [["28", "29"], ["28", "29"], ["01"], ["01"]]
    assert out.site.eq("MAN").all() and len(out) == 72
    assert out.date.iloc[-1] == pd.Timestamp("2024-03-01T23:00Z")
    assert out.ssrdc.iloc[12] == 600


@pytest.mark.parametrize("missing", ["cdsapi", "xarray", "netCDF4", "pyarrow"])
def test_optional_imports_are_local_and_actionable(monkeypatch, tmp_path, missing):
    if missing in {"cdsapi", "netCDF4"}:
        pytest.importorskip("xarray")
    if missing == "cdsapi":
        pytest.importorskip("netCDF4")
    monkeypatch.setitem(sys.modules, missing, None)
    assert nm.io.build_exogenous_synoptic_schema().exogenous_synoptic[-1] == "ssrdc"
    ref = nm.io.read_blh_profiler(pd.DataFrame({"date": ["2023-12-01"], "blh": [100]}))
    assert ref.blh_ref.iloc[0] == 100
    with pytest.raises(ImportError, match=f"pip install {missing}"):
        if missing == "pyarrow":
            nm.io.read_blh_profiler(tmp_path / "example.parquet")
        elif missing == "cdsapi":
            nm.io.fetch_era5_synoptic(
                sites={"A": (0, 0)}, date_from="2023-01-01", date_to="2023-01-01"
            )
        else:
            nm.io.parse_era5_synoptic_dataset(tmp_path / "example.nc")


def test_era5_to_forward_feedback_audit_and_iv():
    pl, sl = _era5(720)
    df = nm.io.parse_era5_synoptic_dataset(pl, sl)
    rng = np.random.default_rng(42)
    df["blh"] = 900 + 3 * (df.z850 - 1450) + rng.normal(0, 20, len(df))
    df["PM25"] = 45 - 0.03 * (df.blh - 900) + rng.normal(0, 3, len(df))
    schema = nm.io.build_exogenous_synoptic_schema()
    assert not schema.inferred and schema.feedback_prone == ("blh",)
    audit = nm.audit_aerosol_feedback(df, "PM25", schema=schema, embargo=6)
    iv = nm.normalise_exogenous_iv(df, "PM25", schema=schema, embargo=6)
    assert (audit.folds.test_start - audit.folds.train_end == pd.Timedelta(hours=7)).all()
    assert set(audit.tests.window) == {"day", "night"}
    assert iv.point_identified and not iv.weak_iv_warning
    pd.testing.assert_frame_equal(iv.audit.projected, audit.projected)
    assert np.isfinite(iv.df.normalised.iloc[-100:]).all()


@pytest.mark.parametrize("kind", ["csv", "parquet", "frame"])
def test_profiler_formats_offsets_mask_and_missing(tmp_path, kind):
    raw = pd.DataFrame(
        {
            "t": ["2024-10-27T01:00:00+01:00", "2024-10-27T01:00:00Z"]
            + [f"2024-10-27T0{i}:00Z" for i in range(2, 9)],
            "id": "001",
            "depth": [0.8, 1.1, -1, 2, 3, np.nan, np.inf, 70, 9.99],
            "ok": [1, 1, 1, 0, None, 1, 1, 1, 1],
        }
    )
    source = tmp_path / f"data.{kind}"
    if kind == "csv":
        raw.to_csv(source, index=False)
    elif kind == "parquet":
        pytest.importorskip("pyarrow")
        raw.to_parquet(source, engine="pyarrow")
    else:
        source = raw
    result = nm.io.read_blh_profiler(
        source,
        time_col="t",
        site_col="id",
        blh_col="depth",
        height_unit="km",
        qa_col="ok",
        missing_values=(9.99,),
    )
    assert result.site.tolist() == ["001", "001"]
    assert result.blh_ref.tolist() == [800, 1100]
    assert result.date.tolist() == list(pd.date_range("2024-10-27", periods=2, freq="h", tz="UTC"))
    assert "blh_ref" not in raw


def test_profiles_in_kelvin_and_independent_blh_mask():
    df = pd.DataFrame(
        {
            "date": ["2024-01-01"] * 3 + ["2024-01-02"] * 2,
            "blh": [0.8, 0.8, 0.8, -1, -1],
            "height": [0.1, 0.5, 0.9, 0.1, 0.5],
            "temp": [18, 13, 300, 3, 8],
            "qa": [True, True, True, True, False],
        }
    )
    kw = dict(height_col="height", temperature_col="temp", height_unit="km", temperature_unit="C")
    out = nm.io.read_blh_profiler(df, **kw)
    assert out.blh_ref.iloc[0] == 800 and np.isnan(out.blh_ref.iloc[1])
    np.testing.assert_allclose(out.temperature_K_100m, [291.15, 276.15])
    np.testing.assert_allclose(out.temperature_K_500m, [286.15, np.nan])
    assert "temperature_K_900m" not in out
    only = nm.io.read_blh_profiler(df.drop(columns="blh"), blh_col=None, **kw)
    pd.testing.assert_frame_equal(only, out.drop(columns="blh_ref"))
    with pytest.raises(DataError, match="Duplicate profile height"):
        nm.io.read_blh_profiler(pd.concat([df, df.iloc[:1]]), **kw)


def test_profiler_alignment_by_site_one_event_once_no_lookahead():
    raw = pd.DataFrame(
        {
            "site": ["A", "B", "A"],
            "date": ["2020-01-01T00:01Z", "2020-01-01T01:00Z", "2020-01-01T00:59Z"],
            "blh": [800, 400, 850],
        }
    )
    ref = nm.io.read_blh_profiler(raw)
    station = pd.DataFrame(
        {
            "date": list(pd.date_range("2020", periods=3, freq="h")) * 2,
            "site": ["A"] * 3 + ["B"] * 3,
            "blh": np.arange(6) + 100,
        }
    )
    exact = nm.io.align_profiler_to_station(ref, station)
    assert exact.blh_ref.dropna().tolist() == [400]
    out = nm.io.align_profiler_to_station(ref, station, tolerance="2h")
    np.testing.assert_allclose(out[out.site == "A"].blh_ref, [np.nan, 850, np.nan])
    np.testing.assert_allclose(out[out.site == "B"].blh_ref, [np.nan, 400, np.nan])
    assert "blh_ref" not in station and len(out) == len(station)
    with pytest.raises(DataError, match="Multi-site"):
        nm.io.align_profiler_to_station(ref, station.drop(columns="site"))
    with pytest.raises(ConfigError, match="distinct"):
        nm.io.align_profiler_to_station(ref, out)
    with pytest.raises(ConfigError, match="tolerance"):
        nm.io.align_profiler_to_station(ref, station, tolerance="-1h")


def test_invalid_profiler_inputs():
    raw = pd.DataFrame({"date": ["2024-01-01"] * 2, "blh": [100, 200]})
    with pytest.raises(DataError, match="Conflicting"):
        nm.io.read_blh_profiler(raw)
    with pytest.raises(DataError, match="Missing profiler"):
        nm.io.read_blh_profiler(raw, qa_col="absent")
    with pytest.raises(DataError, match="timestamps"):
        nm.io.read_blh_profiler(raw.assign(date="oops"))
    with pytest.raises(ConfigError, match="height_unit"):
        nm.io.read_blh_profiler(raw, height_unit="cm")
    with pytest.raises(ConfigError, match="temperature_col"):
        nm.io.read_blh_profiler(raw, height_col="h")


def test_profiler_to_calibration_fusion_and_atmospheric_dataset():
    rng = np.random.default_rng(100)
    dates = pd.date_range("2024", periods=240, freq="h", tz="UTC")
    temp = 280 + rng.normal(0, 3, len(dates))
    height = 800 + (temp - 280) * 35
    station = pd.DataFrame(
        {
            "date": dates,
            "blh": 1.4 * height + rng.normal(0, 10, len(dates)),
            "PM25": rng.uniform(10, 20, len(dates)),
        }
    )
    raw = pd.DataFrame(
        {
            "date": dates.tz_convert("Asia/Shanghai"),
            "blh": height,
            "temp": temp,
            "height": 100,
            "qa": np.arange(len(dates)) % 5 != 0,
        }
    )
    ref = nm.io.read_blh_profiler(raw, height_col="height", temperature_col="temp")
    aligned = nm.io.align_profiler_to_station(ref, station)
    calibration = nm.calibrate_met_errors(aligned, reference_col="blh_ref")
    assert calibration.n_validation == 192 and calibration.rmse_after < calibration.rmse_before
    fusion = nm.fuse_latent_blh(aligned, proxy_cols=["temperature_K_100m"])
    assert np.isfinite(fusion.df[fusion.output_col]).all()
    data = nm.AtmosphericDataset.from_normet_df(
        aligned,
        species_units={"PM25": "ug_m3"},
        met_cols=["blh"],
        vertical_cols=["blh_ref", "temperature_K_100m"],
    )
    np.testing.assert_allclose(data.vertical_or_column["blh_ref"][:, 0], aligned.blh_ref)
    assert data.times.equals(dates)


def test_valid_time_on_run_axis_prevents_lookahead():
    pl, sl = _era5()
    delta = np.timedelta64(1, "h")
    # Earlier forecast origins are not the timestamps for the flux.
    valid = sl.time.values
    forecast = sl.assign_coords(time=valid - delta, valid_time=("time", valid))
    pd.testing.assert_frame_equal(
        nm.io.parse_era5_synoptic_dataset(pl, sl),
        nm.io.parse_era5_synoptic_dataset(pl, forecast),
    )
    with pytest.raises(DataError, match="timestamps differ"):
        nm.io.parse_era5_synoptic_dataset(pl, sl.assign_coords(valid_time=("time", valid + delta)))
    with pytest.raises(DataError, match="one-dimensional"):
        nm.io.parse_era5_synoptic_dataset(
            pl, sl.assign_coords(valid_time=(("time", "step"), valid[:, None]))
        )


def test_era5_scalar_level_and_invalid_conversion_options():
    pl, sl = _era5()
    one = pl.sel(pressure_level=500)
    parse = nm.io.parse_era5_synoptic_dataset
    pd.testing.assert_frame_equal(parse(one, sl, levels=(500,)), parse(pl, sl, levels=(500,)))
    for seconds in (True, np.inf, np.nan, -1, "3600"):
        with pytest.raises(ConfigError, match="accumulation_seconds"):
            parse(pl, sl, accumulation_seconds=seconds)
    sl.ssrdc.attrs["units"] = "W/m²"
    with pytest.raises(ConfigError, match="only to energy"):
        parse(pl, sl, accumulation_seconds=1800)
    with pytest.raises(DataError, match="together"):
        parse(pl.assign_coords(latitude=0), sl.assign_coords(longitude=0))
    with pytest.raises(DataError, match="Ambiguous"):
        parse(pl.expand_dims(latitude=[0, 0.25], longitude=[1]), sl, lat=0.125, lon=1)


def test_cds_rejects_invalid_sites_and_ranges_before_request():
    bad = pd.DataFrame({"site": ["A"], "lat": pd.array([None], dtype="Float64"), "lon": [1.0]})
    for sites in (bad, {"": (0, 0)}, {"A": (91, 0)}, {}):
        with pytest.raises(ConfigError, match="sites"):
            nm.io.fetch_era5_synoptic(
                sites=sites, date_from="2024-01-01", date_to="2024-01-02", client=object()
            )
    with pytest.raises(ConfigError, match="UTC dates"):
        nm.io.fetch_era5_synoptic(
            sites={"A": (0, 0)},
            date_from="2024-01-01T01:00Z",
            date_to="2024-01-02",
            client=object(),
        )


def test_profiler_preserves_close_gates_and_ignores_incidental_index():
    raw = pd.DataFrame(
        {
            "date": pd.DatetimeIndex(["2024-01-01", "2024-01-01"]),
            "h": [100.0011, 100.0012],
            "t": [280.0, 281.0],
            "blh": [500, 500],
        }
    )
    kwargs = dict(height_col="h", temperature_col="t")
    ref = nm.io.read_blh_profiler(raw.set_index("date", drop=False), **kwargs)
    assert ref.columns.is_unique
    assert ref["temperature_K_100.0011m"].item() == 280
    assert ref["temperature_K_100.0012m"].item() == 281
    pd.testing.assert_frame_equal(ref, nm.io.read_blh_profiler(raw.set_index("date"), **kwargs))
    with pytest.raises(DataError, match="real numeric"):
        nm.io.read_blh_profiler(raw.assign(blh=True))


def test_station_index_subsecond_boundaries_and_invalid_tolerance():
    dates = pd.date_range("2023", periods=3, freq="h", unit="s")
    station = pd.DataFrame({"blh": [100, 200, 300]}, index=dates)
    obs = pd.DataFrame({"date": [dates[0] + pd.Timedelta("1ns")], "blh": [1000]})
    ref = nm.io.read_blh_profiler(obs, height_unit="ft")
    exact = nm.io.align_profiler_to_station(ref, station)
    assert exact.blh_ref.isna().all()
    timed = nm.io.align_profiler_to_station(ref, station, tolerance="1h")
    np.testing.assert_allclose(timed.blh_ref, [np.nan, 304.8, np.nan])
    with pytest.raises(ConfigError, match="tolerance"):
        nm.io.align_profiler_to_station(ref, station, tolerance="any")
    with pytest.raises(DataError, match="Duplicate"):
        nm.io.align_profiler_to_station(ref, pd.concat([station, station]))
