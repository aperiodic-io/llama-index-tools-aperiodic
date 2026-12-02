"""
Aperiodic tool spec for LlamaIndex.

Each tool fetches one dataset through the ``aperiodic`` SDK and answers with a
compact JSON summary (row count, first and last interval, statistics and the
last few rows), never the full series, so a result fits in a model's context.
Refusals from the API (plan or preview limits, an unknown symbol) come back as
the tool's text, so an agent can correct its next call.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import date
from typing import Any, Dict, List, Literal, Optional, Tuple, Type

from llama_index.core.bridge.pydantic import BaseModel, Field, ValidationError
from llama_index.core.tools.tool_spec.base import SPEC_FUNCTION_TYPE, BaseToolSpec
from llama_index.core.tools.types import ToolMetadata

from llama_index.tools.aperiodic._client import (
    API_KEY_ENV,
    Coverage,
    Dataset,
    fetch_coverage,
    fetch_frame,
    fetch_symbols,
    resolve_access,
)
from llama_index.tools.aperiodic._errors import AperiodicToolError
from llama_index.tools.aperiodic._summary import (
    DEFAULT_LAST_ROWS,
    MAX_LAST_ROWS,
    summarize_frame,
)
from llama_index.tools.aperiodic._symbols import find_matches

ExchangeName = Literal["binance-futures", "okx-perps", "hyperliquid-perps"]
IntervalName = Literal["15s", "30s", "1m", "5m", "15m", "30m", "1h", "4h", "1d"]
TimestampName = Literal["exchange", "true"]
DerivativeMetricName = Literal["funding", "open_interest", "basis", "derivative_price"]
MetricName = Literal[
    "flow",
    "trade_size",
    "impact",
    "slippage",
    "vtwap",
    "range",
    "returns",
    "updownticks",
    "run_structure",
    "l1_price",
    "l1_imbalance",
    "l1_liquidity",
    "l2_imbalance",
    "l2_liquidity",
]

EXCHANGES: Tuple[str, ...] = ("binance-futures", "okx-perps", "hyperliquid-perps")

MAX_SEARCH_RESULTS = 50

SYMBOL_HELP = (
    "Symbols are Atlas ids: perpetual-BTC-USDT:USDT (binance-futures, okx-perps), "
    "perpetual-BTC-USDC:USDC (hyperliquid-perps), perpetual-XYZ:TSLA-USDC:USDC (a "
    "Hyperliquid HIP-3 market; XYZ is its dex). If unsure of a symbol or its dates, "
    "call aperiodic_symbol_search first."
)

RANGE_HELP = (
    "Exchanges: binance-futures, okx-perps, hyperliquid-perps. Dates are UTC days, "
    "end_date inclusive; result times are UTC interval starts. Use a coarse interval "
    "(1h, 4h, 1d) for long ranges."
)

SUMMARY_HELP = (
    "Returns a compact JSON summary, not the full series: row count, first/last "
    "time, per-column first/last/min/max/mean and the last_n rows. Refusals (plan "
    "or preview limits) come back as an error message."
)


class _RangeInput(BaseModel):
    exchange: ExchangeName = Field(
        description="Venue: binance-futures, okx-perps or hyperliquid-perps."
    )
    symbol: str = Field(
        description=(
            "Atlas symbol id, e.g. perpetual-BTC-USDT:USDT (Binance, OKX), "
            "perpetual-BTC-USDC:USDC (Hyperliquid) or perpetual-XYZ:TSLA-USDC:USDC "
            "(Hyperliquid HIP-3). Find it with aperiodic_symbol_search."
        )
    )
    start_date: date = Field(description="First UTC day, YYYY-MM-DD.")
    end_date: date = Field(description="Last UTC day, YYYY-MM-DD (inclusive).")
    interval: IntervalName = Field(
        default="1h",
        description="Bar length. 15s and 30s are not available on every plan.",
    )
    timestamp: TimestampName = Field(
        default="exchange",
        description=(
            "'exchange': times reported by the venue. 'true': when the data reached "
            "Aperiodic's servers."
        ),
    )
    last_n: int = Field(
        default=DEFAULT_LAST_ROWS,
        ge=0,
        le=MAX_LAST_ROWS,
        description=f"How many of the latest rows to include (0-{MAX_LAST_ROWS}).",
    )


class AperiodicOHLCVInput(_RangeInput):
    """Arguments of aperiodic_ohlcv."""


class AperiodicDerivativesInput(_RangeInput):
    """Arguments of aperiodic_derivatives."""

    metric: DerivativeMetricName = Field(
        description=(
            "funding: funding rate. open_interest: open interest in contracts and "
            "notional. basis: perpetual vs index price, also in bps. "
            "derivative_price: last, mark and index prices."
        )
    )
    columns: Optional[List[str]] = Field(
        default=None,
        description="Columns to summarize; all of them when left out.",
    )


class AperiodicMetricsInput(_RangeInput):
    """Arguments of aperiodic_metrics."""

    metric: MetricName = Field(
        description=(
            "flow: taker buy/sell volume and counts, volume delta, flow toxicity, by "
            "order size. trade_size: volume and counts by order size. impact: price "
            "impact (Amihud, Kyle lambda). slippage: taker slippage in bps. vtwap: "
            "VWAP and TWAP. range: high-low range and price distribution. returns: "
            "realized volatility, jumps, autocorrelation. updownticks: uptick and "
            "downtick counts and volumes. run_structure: runs of same-side trades. "
            "l1_price: best bid/ask and mid. l1_imbalance: top-of-book imbalance. "
            "l1_liquidity: spread and top-of-book depth. l2_imbalance and "
            "l2_liquidity: order book imbalance and depth at several levels."
        )
    )
    columns: Optional[List[str]] = Field(
        default=None,
        description=(
            "Columns to summarize. Left out, the first 8 are summarized and the "
            "result lists all column names."
        ),
    )


class AperiodicSymbolSearchInput(BaseModel):
    """Arguments of aperiodic_symbol_search."""

    query: str = Field(
        min_length=1,
        description=(
            "Asset ticker or name, e.g. 'BTC', 'TSLA', 'XAU', 'gold', 'S&P 500', or "
            "'BTC-USDT' to fix the quote currency. A full Atlas id checks that it "
            "exists."
        ),
    )
    exchange: Optional[ExchangeName] = Field(
        default=None,
        description="Limit to one venue; all three when left out.",
    )
    include_dated_futures: bool = Field(
        default=False,
        description="Also list dated (expiring) futures, e.g. Binance quarterlies.",
    )
    limit: int = Field(
        default=20,
        ge=1,
        le=MAX_SEARCH_RESULTS,
        description=f"Most matches to return (1-{MAX_SEARCH_RESULTS}).",
    )


OHLCV_DESCRIPTION = (
    "Get OHLCV price bars for a perpetual futures contract from Aperiodic: "
    "crypto, tokenized stocks, indices and commodities on Binance, OKX and "
    "Hyperliquid, delisted contracts included. The result's period block is the "
    "whole range as one bar (open, high, low, close, change_pct, volume). "
    f"{SUMMARY_HELP} {SYMBOL_HELP} {RANGE_HELP}"
)

DERIVATIVES_DESCRIPTION = (
    "Get derivatives data for a perpetual futures contract from Aperiodic: "
    "funding (funding rate), open_interest (contracts and notional), basis "
    "(perpetual vs index price) or derivative_price (last, mark and index "
    f"prices). {SUMMARY_HELP} {SYMBOL_HELP} {RANGE_HELP}"
)

METRICS_DESCRIPTION = (
    "Get order flow, liquidity and market microstructure metrics for a "
    "perpetual futures contract from Aperiodic, computed per interval from "
    "trades and the order book (see metric). Datasets have many columns: pass "
    "columns to pick the ones you need (the result lists all of them). "
    f"{SUMMARY_HELP} {SYMBOL_HELP} {RANGE_HELP}"
)

SYMBOL_SEARCH_DESCRIPTION = (
    "Find Aperiodic symbol ids for an asset across perpetual futures on "
    "binance-futures, okx-perps and hyperliquid-perps: crypto, tokenized stocks "
    "(TSLA, NVDA, AAPL), indices (SPX, US500) and commodities (XAU, GOLD, WTI), "
    "delisted contracts included. Search by ticker or common name. Returns "
    "exchange, symbol id and first_day/last_day, the first and last UTC day "
    "Aperiodic has data for the contract (a last_day in the past means it "
    "stopped trading). Call this before the other Aperiodic tools when unsure of "
    "a symbol id or its dates."
)

_INTERVAL_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def estimate_bars(start_date: date, end_date: date, interval: str) -> int:
    """Upper bound on the rows a request returns."""
    match = re.fullmatch(r"(\d+)([smhd])", interval)
    if not match:
        return 0
    seconds = int(match.group(1)) * _INTERVAL_SECONDS[match.group(2)]
    days = (end_date - start_date).days + 1
    return days * 86400 // seconds


def _validation_error_message(error: ValidationError) -> str:
    problems = "; ".join(
        ": ".join(
            part
            for part in (".".join(str(p) for p in item["loc"]), item["msg"])
            if part
        )
        for item in error.errors()
    )
    return f"Invalid arguments: {problems}"


class AperiodicToolSpec(BaseToolSpec):
    """
    Aperiodic tool spec.

    Point-in-time market data for perpetual futures on Binance, OKX and
    Hyperliquid: crypto, tokenized stocks, indices and commodities, delisted
    contracts included. Four tools: symbol search, OHLCV bars, derivatives data
    (funding, open interest, basis) and order flow and liquidity metrics. Each
    answers with a compact JSON summary sized for a model's context.

    Without an API key the tools use Aperiodic's public preview, which serves
    only a small fixed sample. Make a key at https://aperiodic.io/home/api.

    Args:
        api_key: Aperiodic API key. Read from ``APERIODIC_API_KEY`` when not
            passed; the key saved by ``aperiodic.login()`` is used when neither
            is set.
        preview: ``None`` uses a key when one is found, else the public preview.
            ``True`` always uses the preview; ``False`` requires a key.
        max_bars: Largest request, in intervals, the data tools accept.
        cache_seconds: How long symbol lists are reused before being fetched again.

    """

    spec_functions: List[SPEC_FUNCTION_TYPE] = [
        ("aperiodic_symbol_search", "aaperiodic_symbol_search"),
        ("aperiodic_ohlcv", "aaperiodic_ohlcv"),
        ("aperiodic_derivatives", "aaperiodic_derivatives"),
        ("aperiodic_metrics", "aaperiodic_metrics"),
    ]

    _SCHEMAS: Dict[str, Tuple[Type[BaseModel], str]] = {
        "aperiodic_symbol_search": (
            AperiodicSymbolSearchInput,
            SYMBOL_SEARCH_DESCRIPTION,
        ),
        "aperiodic_ohlcv": (AperiodicOHLCVInput, OHLCV_DESCRIPTION),
        "aperiodic_derivatives": (AperiodicDerivativesInput, DERIVATIVES_DESCRIPTION),
        "aperiodic_metrics": (AperiodicMetricsInput, METRICS_DESCRIPTION),
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
        preview: Optional[bool] = None,
        max_bars: int = 250_000,
        cache_seconds: float = 3600.0,
    ) -> None:
        """Initialize the Aperiodic tool spec."""
        import os

        self._api_key = api_key or os.environ.get(API_KEY_ENV) or None
        self.preview = preview
        self.max_bars = max_bars
        self.cache_seconds = cache_seconds
        self._symbol_cache: Dict[str, Tuple[float, List[str]]] = {}
        self._coverage_cache: Optional[Tuple[float, Coverage]] = None

    def __repr__(self) -> str:
        return f"AperiodicToolSpec(preview={self.preview!r}, max_bars={self.max_bars})"

    # -- tool metadata: names, descriptions and argument schemas as in
    # langchain-aperiodic --------------------------------------------------

    def get_fn_schema_from_fn_name(
        self, fn_name: str, spec_functions: Optional[List[SPEC_FUNCTION_TYPE]] = None
    ) -> Optional[Type[BaseModel]]:
        entry = self._SCHEMAS.get(fn_name)
        return entry[0] if entry else None

    def get_metadata_from_fn_name(
        self, fn_name: str, spec_functions: Optional[List[SPEC_FUNCTION_TYPE]] = None
    ) -> Optional[ToolMetadata]:
        entry = self._SCHEMAS.get(fn_name)
        if entry is None:
            return None
        return ToolMetadata(name=fn_name, description=entry[1], fn_schema=entry[0])

    # -- shared helpers ------------------------------------------------------

    def _access(self) -> Tuple[Optional[str], bool]:
        return resolve_access(self._api_key, self.preview)

    @staticmethod
    def _parse(model: Type[BaseModel], kwargs: Dict[str, Any]) -> Any:
        try:
            return model(**kwargs)
        except ValidationError as error:
            raise AperiodicToolError(_validation_error_message(error)) from error

    async def _guarded(self, coro_fn: Any, *args: Any, **kwargs: Any) -> str:
        """Run a tool; refusals and bad arguments come back as text."""
        try:
            return await coro_fn(*args, **kwargs)
        except AperiodicToolError as error:
            return str(error)

    async def _summarize(
        self, dataset: Dataset, model: Type[BaseModel], kwargs: Any
    ) -> str:
        args = self._parse(model, kwargs)
        data = args.model_dump()
        if data["end_date"] < data["start_date"]:
            raise AperiodicToolError(
                "Invalid arguments: end_date must be on or after start_date"
            )
        metric = data.get("metric")
        columns = data.get("columns")
        bars = estimate_bars(data["start_date"], data["end_date"], data["interval"])
        if bars > self.max_bars:
            raise AperiodicToolError(
                f"This request spans about {bars:,} {data['interval']} intervals, "
                f"more than this tool's limit of {self.max_bars:,}. Use a coarser "
                "interval or a shorter date range."
            )
        api_key, preview = self._access()
        frame = await fetch_frame(
            dataset,
            metric=metric,
            exchange=data["exchange"],
            symbol=data["symbol"],
            interval=data["interval"],
            timestamp=data["timestamp"],
            start_date=data["start_date"],
            end_date=data["end_date"],
            api_key=api_key,
            preview=preview,
        )
        request: Dict[str, Any] = {
            "exchange": data["exchange"],
            "symbol": data["symbol"],
            "dataset": metric or dataset,
            "interval": data["interval"],
            "timestamp": data["timestamp"],
            "start_date": data["start_date"].isoformat(),
            "end_date": data["end_date"].isoformat(),
        }
        if preview:
            request["access"] = "public preview (no API key)"
        summary = summarize_frame(
            frame,
            request=request,
            last_n=data["last_n"],
            columns=columns,
            ohlcv=dataset == "ohlcv",
        )
        return json.dumps(summary, ensure_ascii=False, separators=(",", ":"))

    # -- symbol search -------------------------------------------------------

    def _fresh(self, fetched_at: float) -> bool:
        return time.monotonic() - fetched_at < self.cache_seconds

    async def _symbols(self, exchange: str, api_key: str) -> List[str]:
        cached = self._symbol_cache.get(exchange)
        if cached and self._fresh(cached[0]):
            return cached[1]
        symbols = await fetch_symbols(exchange, api_key)
        self._symbol_cache[exchange] = (time.monotonic(), symbols)
        return symbols

    async def _coverage(self, *, required: bool) -> Coverage:
        cached = self._coverage_cache
        if cached and self._fresh(cached[0]):
            return cached[1]
        try:
            coverage = await fetch_coverage()
        except AperiodicToolError:
            if required:
                raise
            return {}
        self._coverage_cache = (time.monotonic(), coverage)
        return coverage

    async def _search(self, kwargs: Dict[str, Any]) -> str:
        args = self._parse(AperiodicSymbolSearchInput, kwargs)
        query, exchange = args.query, args.exchange
        limit = args.limit
        api_key, preview = self._access()
        venues: List[str] = [exchange] if exchange else list(EXCHANGES)
        if api_key and not preview:
            coverage, lists = await asyncio.gather(
                self._coverage(required=False),
                asyncio.gather(*(self._symbols(venue, api_key) for venue in venues)),
            )
            symbols = dict(zip(venues, lists))
        else:
            coverage = await self._coverage(required=True)
            symbols = {venue: list(coverage.get(venue, {})) for venue in venues}

        matches = find_matches(
            query,
            symbols,
            coverage,
            include_dated_futures=args.include_dated_futures,
        )
        result: Dict[str, Any] = {"query": query}
        if preview:
            result["symbol_list"] = (
                "public coverage listing (no API key set); it may miss a few "
                "contracts the full symbol list has"
            )
        result["matches"] = [
            {
                key: value
                for key, value in (
                    ("exchange", match.exchange),
                    ("symbol", match.symbol),
                    ("first_day", match.first_day),
                    ("last_day", match.last_day),
                )
                if value is not None
            }
            for match in matches[:limit]
        ]
        result["total"] = len(matches)
        if not matches:
            result["note"] = (
                "No symbol matched. Search by ticker without the quote currency "
                "(BTC, ETH, TSLA, XAU, GOLD). Hyperliquid HIP-3 markets carry a dex "
                "prefix, e.g. XYZ:TSLA."
            )
        elif len(matches) > limit:
            result["note"] = (
                f"Showing the best {limit} of {len(matches)}. Narrow by exchange or "
                "quote currency (e.g. 'BTC-USDT'), or raise limit."
            )
        return json.dumps(result, ensure_ascii=False, separators=(",", ":"))

    # -- the tools (sync wrappers run the async ones to completion) -----------

    @staticmethod
    def _run(coro: Any) -> str:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()

    async def aaperiodic_symbol_search(
        self,
        query: str,
        exchange: Optional[str] = None,
        include_dated_futures: bool = False,
        limit: int = 20,
    ) -> str:
        """Find Aperiodic symbol ids for an asset (see tool description)."""
        return await self._guarded(
            self._search,
            {
                "query": query,
                "exchange": exchange,
                "include_dated_futures": include_dated_futures,
                "limit": limit,
            },
        )

    def aperiodic_symbol_search(
        self,
        query: str,
        exchange: Optional[str] = None,
        include_dated_futures: bool = False,
        limit: int = 20,
    ) -> str:
        """Find Aperiodic symbol ids for an asset (see tool description)."""
        return self._run(
            self.aaperiodic_symbol_search(query, exchange, include_dated_futures, limit)
        )

    async def aaperiodic_ohlcv(self, **kwargs: Any) -> str:
        """Get OHLCV price bars for a perpetual futures contract."""
        return await self._guarded(
            self._summarize, "ohlcv", AperiodicOHLCVInput, kwargs
        )

    def aperiodic_ohlcv(self, **kwargs: Any) -> str:
        """Get OHLCV price bars for a perpetual futures contract."""
        return self._run(self.aaperiodic_ohlcv(**kwargs))

    async def aaperiodic_derivatives(self, **kwargs: Any) -> str:
        """Get funding, open interest, basis or prices for a perpetual."""
        return await self._guarded(
            self._summarize, "derivatives", AperiodicDerivativesInput, kwargs
        )

    def aperiodic_derivatives(self, **kwargs: Any) -> str:
        """Get funding, open interest, basis or prices for a perpetual."""
        return self._run(self.aaperiodic_derivatives(**kwargs))

    async def aaperiodic_metrics(self, **kwargs: Any) -> str:
        """Get order flow, liquidity and microstructure metrics."""
        return await self._guarded(
            self._summarize, "metrics", AperiodicMetricsInput, kwargs
        )

    def aperiodic_metrics(self, **kwargs: Any) -> str:
        """Get order flow, liquidity and microstructure metrics."""
        return self._run(self.aaperiodic_metrics(**kwargs))
