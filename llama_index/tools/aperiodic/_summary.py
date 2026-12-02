"""Turn an Aperiodic DataFrame into a summary small enough for a model's context."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import pandas as pd
from llama_index.tools.aperiodic._errors import AperiodicToolError

TIME_COLUMN = "time"
"""The interval-start column (UTC) every Aperiodic dataset carries."""

MAX_LAST_ROWS = 50
"""The most rows a tool result ever repeats verbatim."""

DEFAULT_LAST_ROWS = 10

MAX_SUMMARY_COLUMNS = 8
"""Columns summarized when the caller does not choose them."""

SIGNIFICANT_DIGITS = 7

NO_ROWS_NOTE = (
    "No rows. The symbol may not exist on this exchange, or it has no data for "
    "these dates (not yet listed, or delisted). Check the id and its first and "
    "last day with aperiodic_symbol_search."
)


def compact_value(value: Any) -> Any:
    """A JSON-safe value with floats cut to a few significant digits."""
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp | datetime):
        return format_time(value)
    if hasattr(value, "item") and not isinstance(value, str | bytes):
        value = value.item()
    if isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return float(f"{value:.{SIGNIFICANT_DIGITS}g}")
    return str(value)


def format_time(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    stamp = pd.Timestamp(value)
    if stamp.second or stamp.microsecond:
        return stamp.strftime("%Y-%m-%d %H:%M:%S")
    return stamp.strftime("%Y-%m-%d %H:%M")


def _first_valid(series: pd.Series) -> Any:
    index = series.first_valid_index()
    return None if index is None else series.loc[index]


def _last_valid(series: pd.Series) -> Any:
    index = series.last_valid_index()
    return None if index is None else series.loc[index]


def _column_stats(series: pd.Series) -> dict[str, Any]:
    if series.isna().all():
        return {"first": None, "last": None, "min": None, "max": None, "mean": None}
    return {
        "first": compact_value(_first_valid(series)),
        "last": compact_value(_last_valid(series)),
        "min": compact_value(series.min()),
        "max": compact_value(series.max()),
        "mean": compact_value(series.mean()),
    }


def _ohlcv_period(frame: pd.DataFrame) -> dict[str, Any]:
    """The whole range as one bar, plus its change."""
    period: dict[str, Any] = {}
    if "open" in frame:
        period["open"] = compact_value(_first_valid(frame["open"]))
    if "high" in frame:
        period["high"] = compact_value(frame["high"].max())
    if "low" in frame:
        period["low"] = compact_value(frame["low"].min())
    if "close" in frame:
        period["close"] = compact_value(_last_valid(frame["close"]))
    opened, closed = period.get("open"), period.get("close")
    if isinstance(opened, int | float) and isinstance(closed, int | float) and opened:
        period["change_pct"] = compact_value((closed / opened - 1) * 100)
    for column in ("volume", "volume_notional"):
        if column in frame:
            period[column] = compact_value(frame[column].sum())
    return period


def select_columns(
    available: Sequence[str], requested: Sequence[str] | None
) -> list[str]:
    """The columns to summarize: the requested ones, else the first few."""
    if not requested:
        return list(available[:MAX_SUMMARY_COLUMNS])
    unknown = [name for name in requested if name not in available]
    if unknown:
        raise AperiodicToolError(
            f"Unknown column(s): {', '.join(unknown)}. "
            f"This dataset has: {', '.join(available)}."
        )
    return list(dict.fromkeys(requested))


def summarize_frame(
    frame: pd.DataFrame,
    *,
    request: dict[str, Any],
    last_n: int = DEFAULT_LAST_ROWS,
    columns: Sequence[str] | None = None,
    ohlcv: bool = False,
) -> dict[str, Any]:
    """
    Describe ``frame`` in a few hundred tokens, whatever its length.

    The result repeats ``request``, then gives the row count, the first and last
    interval, per-column statistics (or, for OHLCV, the range as one bar) and the
    last ``last_n`` rows (at most ``MAX_LAST_ROWS``).
    """
    summary: dict[str, Any] = dict(request)
    if frame.empty:
        summary["rows"] = 0
        summary["note"] = NO_ROWS_NOTE
        return summary

    value_columns = [name for name in frame.columns if name != TIME_COLUMN]
    selected = select_columns(value_columns, columns)
    has_time = TIME_COLUMN in frame.columns

    summary["rows"] = len(frame)
    if has_time:
        summary["first_time"] = format_time(frame[TIME_COLUMN].iloc[0])
        summary["last_time"] = format_time(frame[TIME_COLUMN].iloc[-1])
        summary["time_zone"] = "UTC, start of each interval"

    if len(selected) < len(value_columns):
        summary["all_columns"] = value_columns
        summary["columns_note"] = (
            f"Summarizing {len(selected)} of {len(value_columns)} columns; "
            "pass columns=[...] to choose others."
        )

    if ohlcv:
        summary["period"] = _ohlcv_period(frame)
    else:
        summary["stats"] = {
            name: _column_stats(frame[name])
            for name in selected
            if pd.api.types.is_numeric_dtype(frame[name])
        }

    shown = max(0, min(last_n, MAX_LAST_ROWS))
    if shown:
        tail = frame.tail(shown)
        header = ([TIME_COLUMN] if has_time else []) + selected
        summary["last_rows"] = {
            "columns": header,
            "rows": [
                [compact_value(value) for value in row]
                for row in tail[header].itertuples(index=False, name=None)
            ],
        }
        if shown < len(frame):
            summary["rows_note"] = f"Showing the last {shown} of {len(frame)} rows."
    return summary
