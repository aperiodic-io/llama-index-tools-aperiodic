"""Calls into the ``aperiodic`` SDK, and how its refusals read to a model."""

from __future__ import annotations

import asyncio
import concurrent.futures
from collections.abc import Coroutine
from datetime import date
from typing import Any, Literal, TypeVar

import aperiodic
import httpx
import pandas as pd
from llama_index.tools.aperiodic._errors import AperiodicToolError

PRICING_URL = "https://aperiodic.io/pricing"
PREVIEW_URL = "https://aperiodic.io/catalog#preview"

API_KEY_ENV = "APERIODIC_API_KEY"

NO_KEY_MESSAGE = (
    f"No Aperiodic API key: set {API_KEY_ENV}, pass api_key=, or run "
    "aperiodic.login() once on this machine. A free account key covers a fixed "
    f"sample of markets and dates; see {PRICING_URL}."
)

PREVIEW_NOTE = (
    "No Aperiodic API key is set, so this used the public preview, which serves "
    f"only a small fixed sample (listed at {PREVIEW_URL}). Set {API_KEY_ENV} for "
    "more: a free account key covers a fixed sample of markets and dates; see "
    f"{PRICING_URL}."
)

Dataset = Literal["ohlcv", "derivatives", "metrics"]

T = TypeVar("T")


def resolve_access(
    api_key: str | None, preview: bool | None
) -> tuple[str | None, bool]:
    """
    The key to send and whether to use the public preview endpoint.

    ``preview=True`` always uses the preview (and its shared demo key).
    ``preview=None`` uses a key when one is found (passed in, ``APERIODIC_API_KEY``
    or the one ``aperiodic.login()`` saved) and falls back to the preview.
    ``preview=False`` requires a key.
    """
    if preview:
        return None, True
    key = api_key or aperiodic.default_api_key()
    if key:
        return key, False
    if preview is False:
        raise AperiodicToolError(NO_KEY_MESSAGE)
    return None, True


def run_sync(coro: Coroutine[Any, Any, T]) -> T:
    """
    Run ``coro`` to completion from synchronous code.

    Inside a running event loop (a notebook, an async framework calling a sync
    tool) the coroutine runs on its own loop in a worker thread, so nothing has
    to patch the caller's loop.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def describe_error(error: Exception, *, preview: bool) -> str:
    """A refusal or failure, worded so a model can correct its next call."""
    if isinstance(error, aperiodic.APIError):
        status = error.status_code
        text = f"Aperiodic API error {status}: {error.message}"
        details = [str(detail) for detail in (error.details or []) if detail]
        if details:
            text += f" ({'; '.join(details)})"
        if preview:
            return f"{text}. {PREVIEW_NOTE}"
        if status == 401:
            return f"{text}. The API key was rejected; check {API_KEY_ENV}."
        if status == 403:
            return f"{text}. See {PRICING_URL} for what each plan covers."
        if status == 429:
            return f"{text}. Rate limited: wait before retrying."
        return text
    if isinstance(error, aperiodic.DownloadError):
        return f"Downloading a data file from Aperiodic failed ({error}). Retry later."
    if isinstance(error, httpx.HTTPError):
        return (
            f"Could not reach Aperiodic ({type(error).__name__}: {error}). Retry later."
        )
    return str(error)


_HANDLED_ERRORS = (
    aperiodic.APIError,
    aperiodic.DownloadError,
    aperiodic.AperiodicDataError,
    httpx.HTTPError,
)


async def fetch_frame(
    dataset: Dataset,
    *,
    metric: str | None,
    exchange: str,
    symbol: str,
    interval: str,
    timestamp: str,
    start_date: date,
    end_date: date,
    api_key: str | None,
    preview: bool,
) -> pd.DataFrame:
    """One dataset for one symbol and date range, as a pandas DataFrame."""
    params: dict[str, Any] = {
        "api_key": api_key,
        "exchange": exchange,
        "symbol": symbol,
        "interval": interval,
        "timestamp": timestamp,
        "start_date": start_date,
        "end_date": end_date,
        "output": "pandas",
        "show_progress": False,
        "preview": preview,
    }
    try:
        if dataset == "ohlcv":
            frame = await aperiodic.get_ohlcv_async(**params)
        elif dataset == "derivatives":
            frame = await aperiodic.get_derivative_metrics_async(
                metric=metric, **params
            )
        else:
            frame = await aperiodic.get_metrics_async(metric=metric, **params)
    except _HANDLED_ERRORS as error:
        raise AperiodicToolError(describe_error(error, preview=preview)) from error
    return frame


async def fetch_symbols(exchange: str, api_key: str) -> list[str]:
    """Every symbol id Aperiodic lists for ``exchange``, delisted ones included."""
    try:
        symbols = await aperiodic.get_symbols_async(api_key=api_key, exchange=exchange)
    except _HANDLED_ERRORS as error:
        raise AperiodicToolError(describe_error(error, preview=False)) from error
    return list(symbols)


Coverage = dict[str, dict[str, tuple[str, str]]]
"""exchange -> symbol id -> (first day, last day)."""


async def fetch_coverage() -> Coverage:
    """
    First and last day Aperiodic holds data for each contract (public, no key).

    Read from the raw data coverage listing: per dataset, venue and symbol, the
    first and last day captured. The days are merged across datasets.
    """
    try:
        listing = await aperiodic.get_raw_coverage_async()
    except _HANDLED_ERRORS as error:
        raise AperiodicToolError(describe_error(error, preview=False)) from error
    return parse_coverage(listing)


def parse_coverage(listing: Any) -> Coverage:
    coverage: Coverage = {}
    if not isinstance(listing, dict):
        return coverage
    datasets = listing.get("coverage", {}).get("datasets", {})
    if not isinstance(datasets, dict):
        return coverage
    for venues in datasets.values():
        if not isinstance(venues, dict):
            continue
        for exchange, symbols in venues.items():
            if not isinstance(symbols, dict):
                continue
            merged = coverage.setdefault(exchange, {})
            for symbol, days in symbols.items():
                first, last = _days(days)
                if not first or not last:
                    continue
                known = merged.get(symbol)
                if known:
                    first, last = min(first, known[0]), max(last, known[1])
                merged[symbol] = (first, last)
    return coverage


def _days(days: Any) -> tuple[str | None, str | None]:
    if not isinstance(days, dict):
        return None, None
    first, last = days.get("first"), days.get("last")
    return (
        first if isinstance(first, str) else None,
        last if isinstance(last, str) else None,
    )
