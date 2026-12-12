"""Built-in example datasets and synthetic generators for the GUI."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

SCM_EXAMPLE_TREATED, SCM_EXAMPLE_CUTOFF, SCM_EXAMPLE_OUTCOME = "2+26 cities", "2015-10-23", "SO2wn"
_SCM_DONORS = (
    "Dongguan",
    "Zhongshan",
    "Foshan",
    "Beihai",
    "Nanning",
    "Nanchang",
    "Xiamen",
    "Taizhou",
    "Ningbo",
    "Guangzhou",
    "Huizhou",
    "Hangzhou",
    "Liuzhou",
    "Shantou",
    "Jiangmen",
    "Heyuan",
    "Quanzhou",
    "Haikou",
    "Shenzhen",
    "Wenzhou",
    "Huzhou",
    "Zhuhai",
    "Fuzhou",
    "Shaoxing",
    "Zhaoqing",
    "Zhoushan",
    "Quzhou",
    "Jinhua",
    "Shaoguan",
    "Sanya",
)


def make_deweather_example(
    n_days: int = 365, start: str = "2020-01-01", seed: int = 42
) -> pd.DataFrame:
    """Generate an hourly synthetic air-quality + ERA5-style meteorology time series."""
    rng, dates = np.random.default_rng(seed), pd.date_range(start, periods=n_days * 24, freq="h")
    n, hour, doy = (
        len(dates),
        dates.hour.to_numpy(dtype=float),
        dates.dayofyear.to_numpy(dtype=float),
    )
    season, rush, solar = (
        np.sin(2 * np.pi * (doy - 80) / 365),
        np.sin(2 * np.pi * (hour - 8) / 24),
        np.maximum(0, np.sin(2 * np.pi * (hour - 6) / 24)),
    )
    t2m = 285 + 10 * season + 3 * solar + rng.normal(0, 1, n)
    u10, v10 = rng.normal(-1.0, 2.0, n), rng.normal(0.0, 2.0, n)
    ws = np.sqrt(u10**2 + v10**2)
    pm25 = np.clip(
        20 - 6 * season + 8 * np.maximum(0, rush) - 1.5 * ws + rng.normal(0, 5, n), 1, 120
    )
    no2 = np.clip(
        30 + 10 * np.maximum(0, rush) - 4 * season - 1.0 * ws + rng.normal(0, 5, n), 0, 120
    )
    return pd.DataFrame(
        {
            "date": dates,
            "PM2.5": pm25,
            "PM10": np.clip(pm25 * 1.5 + rng.normal(0, 5, n), 0, 200),
            "NO2": no2,
            "O3": np.clip(30 + 20 * season + 10 * solar - 0.3 * no2 + rng.normal(0, 5, n), 0, 120),
            "SO2": np.clip(5 - 2 * season + rng.normal(0, 2, n), 0, 30),
            "CO": np.clip(0.5 + 0.2 * np.maximum(0, rush) + rng.normal(0, 0.1, n), 0.1, 3.0),
            "u10": u10,
            "v10": v10,
            "t2m": t2m,
            "d2m": t2m - 8 + rng.normal(0, 1, n),
            "blh": np.clip(300 + 1500 * solar + rng.normal(0, 80, n), 50, 3500),
            "sp": 101325 + 400 * season + rng.normal(0, 200, n),
            "ssrd": np.maximum(0, 2.5e6 * solar * (0.7 + 0.3 * season) + rng.normal(0, 5e4, n)),
            "tcc": np.clip(0.5 - 0.1 * season + rng.normal(0, 0.15, n), 0.0, 1.0),
            "tp": np.maximum(0, rng.exponential(5e-5, n) * (rng.random(n) < 0.04)),
            "rh2m": np.clip(80 - 5 * season - 3 * solar + rng.normal(0, 4, n), 30, 100),
            "ws": ws,
            "wd": (np.degrees(np.arctan2(-u10, -v10)) + 360.0) % 360.0,
        }
    )


def make_scm_example(
    start: str = "2015-01-01", end: str = "2016-07-01", seed: int = 42
) -> pd.DataFrame:
    """Generate a weekly long panel for synthetic control with a ~35% treated step-down."""
    rng, cutoff, dates = (
        np.random.default_rng(seed),
        pd.Timestamp(SCM_EXAMPLE_CUTOFF),
        pd.date_range(start, end, freq="W-SUN"),
    )
    nw = len(dates)
    common = 60 + 5 * np.sin(2 * np.pi * np.arange(nw) / 52) + rng.normal(0, 3, nw)
    frames = []
    for unit in (SCM_EXAMPLE_TREATED, *_SCM_DONORS):
        so2wn = common * rng.uniform(0.6, 1.4) + rng.normal(0, 4, nw)
        if unit == SCM_EXAMPLE_TREATED:
            so2wn[dates >= cutoff] *= 0.65
        so2wn = np.maximum(so2wn, 1.0)
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ID": unit,
                    "SO2": so2wn + rng.normal(0, 2, nw),
                    "SO2wn": so2wn,
                    "NO2wn": so2wn * 0.58 + rng.normal(0, 3, nw),
                    "PM2.5wn": so2wn * 1.05 + rng.normal(0, 6, nw),
                    "PM10wn": so2wn * 1.75 + rng.normal(0, 10, nw),
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    for col in df.columns:
        if col not in ("date", "ID"):
            df[col] = df[col].clip(lower=0)
    return df


@dataclass(frozen=True)
class Example:
    key: str
    title: str
    description: str
    source: str
    target: str
    features: tuple[str, ...] | None
    load: Callable[[], pd.DataFrame]
    code: str
    imports: tuple[str, ...]


def _load_ds(name: str) -> pd.DataFrame:
    import normet as nm

    return getattr(nm.datasets, name)()


EXAMPLES: dict[str, Example] = {
    "my1": Example(
        "my1",
        "London Marylebone Road NO₂ (2020)",
        "Hourly NO₂ at a kerbside site with ERA5 meteorology, January to August 2020: the UK's COVID-19 lockdown falls in it.",
        "the normet paper's deweathering case study",
        "NO2",
        ("ws", "wd", "temp", "RH", "atmos_pres", "blh", "tcc", "tp", "ssrd"),
        lambda: _load_ds("load_my1"),
        "df = nm.datasets.load_my1()",
        ("import normet as nm",),
    ),
    "my1_pm25": Example(
        "my1_pm25",
        "London Marylebone Road PM2.5 (2020)",
        "Hourly PM2.5 at the same site, its own wind and temperature with ERA5's other fields, January to August 2020.",
        "the normet paper's transport-aware case study",
        "pm25",
        ("ws", "wd", "temp", "u10", "v10", "d2m", "blh", "sp", "ssrd", "tcc", "tp"),
        lambda: _load_ds("load_my1_pm25"),
        "df = nm.datasets.load_my1_pm25()",
        ("import normet as nm",),
    ),
    "synthetic": Example(
        "synthetic",
        "Synthetic site, one year hourly (normet)",
        "A year of hourly PM2.5 with ERA5-style meteorology, its seasonal, rush-hour and wind signals known.",
        "normet's synthetic generator",
        "PM2.5",
        None,
        make_deweather_example,
        "df = make_deweather_example()",
        ("from normet.gui._examples import make_deweather_example",),
    ),
}
