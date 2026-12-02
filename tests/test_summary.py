from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from llama_index.tools.aperiodic._errors import AperiodicToolError

from llama_index.tools.aperiodic._summary import (
    MAX_LAST_ROWS,
    compact_value,
    format_time,
    select_columns,
    summarize_frame,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        (pd.NaT, None),
        (float("nan"), None),
        (np.float32(0.1), 0.1),
        (np.float64(104544.734567), 104544.7),
        (np.int32(7), 7),
        (np.bool_(True), True),
        (math.inf, None),
        ("text", "text"),
    ],
)
def test_compact_value(value: object, expected: object) -> None:
    assert compact_value(value) == expected


def test_format_time_keeps_seconds_only_when_needed() -> None:
    assert format_time(pd.Timestamp("2025-05-01 10:05:00")) == "2025-05-01 10:05"
    assert format_time(pd.Timestamp("2025-05-01 10:05:15")) == "2025-05-01 10:05:15"


def test_select_columns() -> None:
    columns = [f"c{index}" for index in range(10)]
    assert select_columns(columns, None) == columns[:8]
    assert select_columns(columns, ["c9", "c9", "c1"]) == ["c9", "c1"]
    with pytest.raises(AperiodicToolError, match="Unknown column"):
        select_columns(columns, ["x"])


def test_last_n_is_capped() -> None:
    frame = pd.DataFrame(
        {
            "time": pd.date_range("2025-01-01", periods=200, freq="1min"),
            "v": range(200),
        }
    )
    summary = summarize_frame(frame, request={}, last_n=500)
    assert len(summary["last_rows"]["rows"]) == MAX_LAST_ROWS


def test_last_n_zero_omits_rows() -> None:
    frame = pd.DataFrame(
        {"time": pd.date_range("2025-01-01", periods=3, freq="1h"), "v": [1, 2, 3]}
    )
    summary = summarize_frame(frame, request={"symbol": "x"}, last_n=0)
    assert "last_rows" not in summary
    assert summary["symbol"] == "x"
    assert summary["stats"]["v"] == {
        "first": 1,
        "last": 3,
        "min": 1,
        "max": 3,
        "mean": 2.0,
    }


def test_all_missing_column() -> None:
    frame = pd.DataFrame(
        {
            "time": pd.date_range("2025-01-01", periods=2, freq="1h"),
            "v": [np.nan, np.nan],
        }
    )
    summary = summarize_frame(frame, request={})
    assert summary["stats"]["v"]["mean"] is None
