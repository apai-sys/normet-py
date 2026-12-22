"""Offline mocked CI tests for Open-Meteo Previous-Runs vintage forecast adapter (PR 5)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

import normet as nm
from normet.foundation import (
    ChronosEstimator,
    VintageForecastTable,
    add_calendar_covariates,
    chronos_backtest,
)
from normet.io import OPENMETEO_VINTAGE_DEFAULT, fetch_openmeteo_vintage_forecasts


def _make_mock_payload(start: str, n_hours: int, leads: tuple[int, ...] = (1, 2)) -> dict[str, Any]:
    times = pd.date_range(start, periods=n_hours, freq="h")
    hourly: dict[str, Any] = {"time": [ts.strftime("%Y-%m-%dT%H:%M") for ts in times]}
    for d in leads:
        hourly[f"temperature_2m_previous_day{d}"] = [
            10.0 + 0.1 * d + (i % 24) * 0.2 for i in range(n_hours)
        ]
        hourly[f"dew_point_2m_previous_day{d}"] = [6.0 + 0.1 * d for _ in range(n_hours)]
        hourly[f"relative_humidity_2m_previous_day{d}"] = [75.0 for _ in range(n_hours)]
        hourly[f"surface_pressure_previous_day{d}"] = [1012.0 for _ in range(n_hours)]
        hourly[f"cloud_cover_previous_day{d}"] = [40.0 for _ in range(n_hours)]
        hourly[f"precipitation_previous_day{d}"] = [0.2 for _ in range(n_hours)]
        hourly[f"shortwave_radiation_previous_day{d}"] = [120.0 for _ in range(n_hours)]
        hourly[f"wind_speed_10m_previous_day{d}"] = [3.5 + 0.3 * d for _ in range(n_hours)]
        hourly[f"wind_direction_10m_previous_day{d}"] = [220.0 for _ in range(n_hours)]
        hourly[f"boundary_layer_height_previous_day{d}"] = [None for _ in range(n_hours)]
    return {"hourly": hourly}


def test_fetch_openmeteo_vintage_forecasts_schema_units_and_missing_blh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import normet.io.openmeteo as om

    seen_params: list[dict[str, Any]] = []

    def _fake_request(url: str, *, params: dict[str, Any], timeout: float = 60.0) -> Any:
        assert "previous-runs-api.open-meteo.com" in url
        seen_params.append(dict(params))
        return SimpleNamespace(json=lambda: _make_mock_payload("2025-01-10", 48, leads=(1, 2)))

    monkeypatch.setattr(om, "request_with_retry", _fake_request)

    with pytest.warns(UserWarning, match="boundary_layer_height|blh"):
        df = fetch_openmeteo_vintage_forecasts(
            sites={"MY1": (51.5225, -0.1546), "KC1": (51.5210, -0.2135)},
            date_from="2025-01-10",
            date_to="2025-01-11",
            lead_days=(1, 2),
            model="ecmwf_ifs025",
            variables=[*OPENMETEO_VINTAGE_DEFAULT, "boundary_layer_height"],
            availability_lag_hours=6.0,
            era5_units=True,
            drop_missing_vars=True,
        )

    assert len(seen_params) == 2
    assert seen_params[0]["models"] == "ecmwf_ifs025"
    assert "blh" not in df.columns
    assert df.attrs["dropped_missing_vars"] == ("blh",)
    assert df.attrs["vintage_reconstruction"] == "openmeteo_previous_runs"
    assert df.attrs["availability_lag_hours"] == 6.0

    # ERA5 unit conversions applied cleanly
    assert float(df["t2m"].min()) > 270.0  # Kelvin
    assert float(df["sp"].min()) > 100_000.0  # Pascals
    assert {"u10", "v10"} <= set(df.columns)
    assert (df["weather_source"] == "operational_forecast").all()
    assert (df["member"] == "ecmwf_ifs025").all()

    # Exact vintage timestamp invariants
    assert (df["available_time"] == df["issue_time"] + pd.Timedelta(hours=6)).all()
    # `previous_day{d}` is the forecast made 24*d hours before each valid hour, not at 00:00 UTC
    assert sorted(df["lead_hours"].unique()) == [24.0, 48.0]
    assert np.allclose(
        df["lead_hours"].to_numpy(),
        (df["valid_time"] - df["issue_time"]).dt.total_seconds().to_numpy() / 3600.0,
    )

    # Multi-site table rejects ambiguous un-filtered VintageForecastTable, accepts site=...
    with pytest.raises(ValueError, match="multiple sites"):
        VintageForecastTable(df)
    vt_my1 = VintageForecastTable(df, site="MY1")
    assert vt_my1.weather_source == "operational_forecast"
    assert "site" not in vt_my1.covariate_columns
    assert "t2m" in vt_my1.covariate_columns
    assert nm.fetch_openmeteo_vintage_forecasts is fetch_openmeteo_vintage_forecasts


def test_openmeteo_vintage_validation_and_backtest_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import normet.io.openmeteo as om

    with pytest.raises(ValueError, match="lead_days"):
        fetch_openmeteo_vintage_forecasts(
            sites={"MY1": (51.5, -0.15)},
            date_from="2025-01-10",
            date_to="2025-01-11",
            lead_days=(0,),
        )
    with pytest.raises(ValueError, match="availability_lag_hours"):
        fetch_openmeteo_vintage_forecasts(
            sites={"MY1": (51.5, -0.15)},
            date_from="2025-01-10",
            date_to="2025-01-11",
            availability_lag_hours=-1.0,
        )

    # End-to-end replay into PR 2 chronos_backtest(target_aggregation="max")
    n_hours = 240  # 10 days
    monkeypatch.setattr(
        om,
        "request_with_retry",
        lambda url, *, params, timeout=60.0: SimpleNamespace(
            json=lambda: _make_mock_payload("2025-01-01", n_hours, leads=(1, 2))
        ),
    )
    vdf = fetch_openmeteo_vintage_forecasts(
        sites={"MY1": (51.5225, -0.1546)},
        date_from="2025-01-01",
        date_to="2025-01-10",
        lead_days=(1, 2),
        availability_lag_hours=6.0,
    )

    idx = pd.date_range("2025-01-01", periods=n_hours, freq="h")
    rng = np.random.default_rng(19)
    obs_df = pd.DataFrame(
        {
            "NO2": 35.0
            + 10.0 * np.sin(2 * np.pi * idx.hour / 24.0)
            + rng.normal(0.0, 2.0, n_hours),
            "t2m": 283.0 + rng.normal(0.0, 1.0, n_hours),
            "ws": 4.0 + rng.normal(0.0, 0.5, n_hours),
        },
        index=idx,
    )
    obs_df = add_calendar_covariates(obs_df)

    # Lightweight native-aggregate Chronos-3 stub
    qs = np.asarray([0.1, 0.5, 0.9], dtype=float)

    class _AggStubPipe:
        quantiles = list(qs)

        def predict(
            self, inputs, prediction_length=24, *, aggregation=None, aggregation_indices=None, **kw
        ):
            out = []
            for it in inputs:
                h = np.asarray(it["target"], dtype=float)
                peak = float(np.nanpercentile(h[-48:], 90))
                if aggregation is not None:
                    blk = np.array([[peak - 4.0], [peak], [peak + 4.0]], dtype=float)
                else:
                    blk = np.vstack(
                        [np.full(prediction_length, peak + s) for s in (-4.0, 0.0, 4.0)]
                    )
                out.append(blk[None, ...])
            return out

    est = ChronosEstimator(
        model_name="amazon/chronos-3-small",
        context_length=120,
        prediction_length=24,
        device="cpu",
    )
    est._pipeline = _AggStubPipe()
    est._quantiles = qs

    bt = chronos_backtest(
        est,
        obs_df,
        "NO2",
        covariates=["t2m", "ws"],
        horizon=24,
        stride=24,
        target_aggregation="max",
        vintage_df=vdf,
        weather_source="operational_forecast",
    )
    assert bt["metadata"]["weather_source"] == "operational_forecast"
    assert bt["metadata"]["target_aggregation"] == "max"
    assert bt["metadata"]["is_posthoc_weather"] is False
    assert len(bt["predictions"]) >= 3

    # Also verify multi-site vintage_df forwards site= cleanly through chronos_backtest
    vdf_multi = fetch_openmeteo_vintage_forecasts(
        sites={"MY1": (51.5225, -0.1546), "KC1": (51.5210, -0.2135)},
        date_from="2025-01-01",
        date_to="2025-01-10",
        lead_days=(1, 2),
        availability_lag_hours=6.0,
    )
    bt_site = chronos_backtest(
        est,
        obs_df,
        "NO2",
        covariates=["t2m", "ws"],
        horizon=24,
        stride=24,
        target_aggregation="max",
        vintage_df=vdf_multi,
        site="MY1",
        weather_source="operational_forecast",
    )
    assert bt_site["metadata"]["weather_source"] == "operational_forecast"
    assert len(bt_site["predictions"]) == len(bt["predictions"])


def test_openmeteo_vintage_never_offers_a_forecast_before_it_was_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At 00:00 the afternoon's day-1 forecast is still to come: day 2 has to serve those hours."""
    import normet.io.openmeteo as om

    payload = _make_mock_payload("2025-01-01", 24 * 6, leads=(1, 2))
    monkeypatch.setattr(
        om,
        "request_with_retry",
        lambda url, *, params, timeout=60.0: SimpleNamespace(json=lambda: payload),
    )
    kw = dict(sites={"MY1": (51.5, -0.15)}, date_from="2025-01-01", date_to="2025-01-06")
    origin = pd.Timestamp("2025-01-04")
    window = pd.date_range(origin, periods=24, freq="h")

    both = VintageForecastTable(fetch_openmeteo_vintage_forecasts(**kw, lead_days=(1, 2)))
    got = both.resolve_window(origin, window, ["ws"])
    assert got is not None
    assert got.met_available_time <= origin
    # the mock wind is 3.5 + 0.3 d
    wind = got.member_frames["det"]["ws"].to_numpy()
    np.testing.assert_allclose(wind[:19], 3.8)
    np.testing.assert_allclose(wind[19:], 4.1)

    day_one = VintageForecastTable(fetch_openmeteo_vintage_forecasts(**kw, lead_days=(1,)))
    assert day_one.resolve_window(origin, window, ["ws"]) is None
