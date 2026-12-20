"""The names the app, the window and the assistant preselect columns by."""

import pytest

from normet.agent.readings import role
from normet.data.datasets import load_my1, load_my1_pm25
from normet.utils.columns import MET_NAMES, POLLUTANTS, is_met, is_pollutant


@pytest.mark.parametrize(
    "name",
    ["atmos_pres", "RH", "air_temp", "dew_point", "wind_speed", "cloud_cover", "WS_ERA5", "PRES"],
)
def test_meteorology_is_known_by_its_name(name):
    assert is_met(name)
    assert role(name) == "met"


@pytest.mark.parametrize("name", ["PM2.5", "pm25", "NOx", "NOXasNO2", "Ox", "NO2_obs", "so2_ugm3"])
def test_pollutants_are_known_by_their_names(name):
    assert is_pollutant(name)
    assert role(name) == "pollutant"


@pytest.mark.parametrize("name", ["count", "concentration", "species", "lon", "spd_limit", "date"])
def test_a_name_that_only_contains_a_known_one_is_neither(name):
    assert not is_met(name)
    assert not is_pollutant(name)


def test_the_lists_are_in_the_case_they_are_matched_in():
    assert all(name == name.lower() for name in MET_NAMES)
    assert all(name == name.upper() for name in POLLUTANTS)


@pytest.mark.parametrize("load", [load_my1, load_my1_pm25])
def test_every_column_of_the_london_examples_is_recognised(load):
    columns = [c for c in load().columns if c != "date"]
    assert is_pollutant(columns[0])
    assert [c for c in columns[1:] if not is_met(c)] == []
