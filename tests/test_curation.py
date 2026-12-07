"""The Exclude box's syntax: spans of time, and the rows they leave out."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from normet.io.curation import excluded_mask, exclusion_lines, parse_exclusions


def test_a_date_alone_is_its_whole_day():
    ((start, end),) = parse_exclusions("2020-03-23")
    assert start == pd.Timestamp("2020-03-23")
    assert end == pd.Timestamp("2020-03-23 23:59:59")


def test_a_span_is_inclusive_and_reversed_spans_are_put_in_order():
    ((start, end),) = parse_exclusions("2020-03-23 .. 2020-04-05")
    assert (start, end) == (
        pd.Timestamp("2020-03-23"),
        pd.Timestamp("2020-04-05 23:59:59"),
    )
    ((start, end),) = parse_exclusions("2020-04-05 10:00 .. 2020-03-23 08:00")
    assert (start, end) == (
        pd.Timestamp("2020-03-23 08:00"),
        pd.Timestamp("2020-04-05 10:00"),
    )


def test_spans_merge_where_they_meet_and_comments_are_passed_over():
    spans = parse_exclusions("# a note\n2020-01-01 .. 2020-01-03\n\n2020-01-03 .. 2020-01-05\n")
    assert spans == [(pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-05 23:59:59"))]


def test_a_line_that_is_not_a_time_is_named():
    with pytest.raises(ValueError, match="not a time"):
        parse_exclusions("lockdown")


def test_the_mask_keeps_a_zone_aware_record_on_its_wall_clock():
    dates = pd.Series(pd.date_range("2020-03-20", periods=8 * 24, freq="h", tz="Asia/Shanghai"))
    mask = excluded_mask(dates, parse_exclusions("2020-03-23"))
    assert mask.sum() == 24
    assert dates[mask].iloc[0].strftime("%Y-%m-%d %H:%M") == "2020-03-23 00:00"


def test_the_lines_round_trip_through_the_box():
    dates = pd.Series(pd.date_range("2020-01-01", periods=10, freq="h"))
    spans = parse_exclusions("2020-01-01 03:00 .. 2020-01-01 05:00")
    lines = exclusion_lines(spans)
    assert lines == ["2020-01-01 03:00 .. 2020-01-01 05:00"]
    np.testing.assert_array_equal(
        excluded_mask(dates, parse_exclusions(lines)), excluded_mask(dates, spans)
    )
