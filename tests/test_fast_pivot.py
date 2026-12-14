"""The numpy pivot behind every SCM backend reproduces ``pivot_table`` bit for bit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from normet.causal._common import _pivot_mean_fast, pivot_panel


def _reference(df: pd.DataFrame) -> pd.DataFrame:
    return df.pivot_table(index="date", columns="unit", values="y", aggfunc="mean").sort_index()


def _assert_bitwise(fast: pd.DataFrame | None, ref: pd.DataFrame) -> None:
    assert fast is not None
    pd.testing.assert_frame_equal(fast, ref, check_exact=True)
    np.testing.assert_array_equal(
        fast.to_numpy().view(np.int64), ref.to_numpy(dtype=float).view(np.int64)
    )


def _long(n_dates: int, units: list, seed: int, *, tz: str | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n_dates, freq="h", tz=tz)
    df = pd.DataFrame(
        {
            "date": np.repeat(dates, len(units)),
            "unit": np.tile(np.asarray(units, dtype=object), n_dates),
            "y": rng.normal(10, 3, n_dates * len(units)),
        }
    )
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


@pytest.mark.parametrize("seed", range(4))
def test_shuffled_panel_with_gaps_matches(seed):
    rng = np.random.default_rng(seed)
    df = _long(300, [f"S{i}" for i in range(9)], seed)
    df = df.drop(index=df.index[rng.choice(len(df), 400, replace=False)])  # missing cells
    df.loc[rng.choice(df.index, 150, replace=False), "y"] = np.nan  # NaN values
    df.loc[df["unit"] == "S3", "y"] = np.nan  # an all-NaN unit is dropped
    df.loc[df["date"] == df["date"].min(), "y"] = np.nan  # an all-NaN date is dropped
    df.loc[df.index[:3], "y"] = [-0.0, np.inf, -np.inf]
    _assert_bitwise(_pivot_mean_fast(df, "date", "unit", "y"), _reference(df))


@pytest.mark.parametrize(
    "units",
    [[3, 1, 2], ["b", "a", "c"], [2.5, -1.0, 7.0], ["b", 1, "c"]],
    ids=["int", "str", "float", "mixed"],
)
def test_unit_key_types_match(units):
    df = _long(50, units, 1)
    _assert_bitwise(_pivot_mean_fast(df, "date", "unit", "y"), _reference(df))


def test_timezone_aware_dates_and_integer_values_match():
    df = _long(60, ["x", "y"], 2, tz="Europe/London")
    df["y"] = (df["y"] * 10).round().astype(np.int64)
    _assert_bitwise(_pivot_mean_fast(df, "date", "unit", "y"), _reference(df))


def test_declines_where_pandas_semantics_differ():
    df = _long(20, ["a", "b"], 3)
    dup = pd.concat([df, df.iloc[:5]], ignore_index=True)  # repeated cells: Kahan mean
    assert _pivot_mean_fast(dup, "date", "unit", "y") is None
    cat = df.assign(unit=df["unit"].astype("category"))
    assert _pivot_mean_fast(cat, "date", "unit", "y") is None
    nullable = df.assign(y=(df["y"] * 10).round().astype("Int64"))
    assert _pivot_mean_fast(nullable, "date", "unit", "y") is None
    # pivot_panel still answers through pivot_table in every declined case.
    for frame in (dup, cat, nullable):
        panel, donors = pivot_panel(
            frame, date_col="date", unit_col="unit", outcome_col="y", treated_unit="a"
        )
        assert donors == ["b"] and len(panel) == 20
