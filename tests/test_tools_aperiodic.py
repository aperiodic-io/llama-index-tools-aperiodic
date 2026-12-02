"""Tool behaviour with the SDK replaced by a fake (see conftest.py)."""

from __future__ import annotations

import json
from typing import Any, get_args

import aperiodic
import httpx
import pytest
from llama_index.core.tools import FunctionTool
from llama_index.core.tools.tool_spec.base import BaseToolSpec

from llama_index.tools.aperiodic import AperiodicToolSpec
from llama_index.tools.aperiodic import base as base_module
from llama_index.tools.aperiodic._client import (
    PREVIEW_URL,
    PRICING_URL,
    describe_error,
)
from llama_index.tools.aperiodic.base import estimate_bars

from .conftest import API_KEY, FakeSDK, wide_frame

RANGE: dict[str, Any] = {
    "exchange": "binance-futures",
    "symbol": "perpetual-BTC-USDT:USDT",
    "interval": "5m",
    "start_date": "2025-05-01",
    "end_date": "2025-05-01",
}

NAMES = [
    "aperiodic_symbol_search",
    "aperiodic_ohlcv",
    "aperiodic_derivatives",
    "aperiodic_metrics",
]


def tools_of(**kwargs: Any) -> dict[str, FunctionTool]:
    return {t.metadata.name: t for t in AperiodicToolSpec(**kwargs).to_tool_list()}


def run(tool: FunctionTool, **args: Any) -> str:
    return str(tool.call(**args).content)


def run_json(tool: FunctionTool, **args: Any) -> dict[str, Any]:
    result = json.loads(run(tool, **args))
    assert isinstance(result, dict)
    return result


def test_class() -> None:
    assert BaseToolSpec.__name__ in [b.__name__ for b in AperiodicToolSpec.__mro__]


def test_tool_names_and_order() -> None:
    assert list(tools_of()) == NAMES


@pytest.mark.parametrize(
    ("ours", "sdk"),
    [
        (base_module.ExchangeName, ["binance-futures", "okx-perps"]),
        (base_module.IntervalName, ["1m", "5m", "1h", "1d"]),
    ],
)
def test_literals_contain_expected_values(ours: Any, sdk: list[str]) -> None:
    assert set(sdk) <= set(get_args(ours))


def test_model_facing_schemas() -> None:
    tools = tools_of()
    ohlcv = tools["aperiodic_ohlcv"].metadata.get_parameters_dict()
    assert set(ohlcv["required"]) == {"exchange", "symbol", "start_date", "end_date"}
    assert set(ohlcv["properties"]) == {
        "exchange",
        "symbol",
        "start_date",
        "end_date",
        "interval",
        "timestamp",
        "last_n",
    }
    metrics = tools["aperiodic_metrics"].metadata.get_parameters_dict()
    assert "metric" in metrics["required"]
    assert "columns" in metrics["properties"]
    search = tools["aperiodic_symbol_search"].metadata.get_parameters_dict()
    assert search["required"] == ["query"]


def test_descriptions_guide_the_model() -> None:
    for name, tool in tools_of().items():
        description = tool.metadata.description
        assert "perpetual" in description
        if name != "aperiodic_symbol_search":
            assert "aperiodic_symbol_search" in description
            assert "compact JSON summary" in description


def test_ohlcv_summary(fake_sdk: FakeSDK) -> None:
    result = run_json(tools_of(api_key=API_KEY)["aperiodic_ohlcv"], **RANGE)
    assert result["rows"] == 288
    assert result["first_time"] == "2025-05-01 00:00"
    assert result["dataset"] == "ohlcv"
    assert "access" not in result
    assert result["period"]["open"] == 99.5
    assert result["period"]["close"] == 387.0
    name, kwargs = fake_sdk.calls[-1]
    assert name == "get_ohlcv_async"
    assert kwargs["api_key"] == API_KEY
    assert kwargs["preview"] is False
    assert kwargs["output"] == "pandas"


def test_output_is_compact(fake_sdk: FakeSDK) -> None:
    text = run(tools_of(api_key=API_KEY)["aperiodic_ohlcv"], **RANGE)
    assert len(text) < 4000
    assert ": " not in text.split('"request"')[0]


def test_defaults_are_applied(fake_sdk: FakeSDK) -> None:
    args = {k: v for k, v in RANGE.items() if k != "interval"}
    run(tools_of(api_key=API_KEY)["aperiodic_ohlcv"], **args)
    kwargs = fake_sdk.calls[-1][1]
    assert kwargs["interval"] == "1h"
    assert kwargs["timestamp"] == "exchange"


def test_derivatives_pass_metric(fake_sdk: FakeSDK) -> None:
    run(
        tools_of(api_key=API_KEY)["aperiodic_derivatives"],
        metric="funding",
        **RANGE,
    )
    name, kwargs = fake_sdk.calls[-1]
    assert name == "get_derivative_metrics_async"
    assert kwargs["metric"] == "funding"


def test_metrics_default_columns_are_capped(fake_sdk: FakeSDK) -> None:
    fake_sdk.frame = wide_frame(columns=12)
    result = run_json(
        tools_of(api_key=API_KEY)["aperiodic_metrics"], metric="flow", **RANGE
    )
    assert fake_sdk.calls[-1][0] == "get_metrics_async"
    assert fake_sdk.calls[-1][1]["metric"] == "flow"
    assert list(result["stats"]) == [f"col_{index}" for index in range(8)]
    assert len(result["all_columns"]) == 12


def test_metrics_chosen_columns(fake_sdk: FakeSDK) -> None:
    fake_sdk.frame = wide_frame(columns=12)
    result = run_json(
        tools_of(api_key=API_KEY)["aperiodic_metrics"],
        metric="flow",
        columns=["col_11", "col_3"],
        **RANGE,
    )
    assert list(result["stats"]) == ["col_11", "col_3"]


def test_no_key_falls_back_to_preview(fake_sdk: FakeSDK) -> None:
    result = run_json(tools_of()["aperiodic_ohlcv"], **RANGE)
    _, kwargs = fake_sdk.calls[-1]
    assert kwargs["preview"] is True
    assert kwargs["api_key"] is None
    assert result["access"] == "public preview (no API key)"


def test_env_key_is_used(fake_sdk: FakeSDK, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APERIODIC_API_KEY", "env-key")
    run(tools_of()["aperiodic_ohlcv"], **RANGE)
    assert fake_sdk.calls[-1][1]["api_key"] == "env-key"
    assert fake_sdk.calls[-1][1]["preview"] is False


def test_saved_login_key_is_used(
    fake_sdk: FakeSDK, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(aperiodic, "default_api_key", lambda: "saved-key")
    run(tools_of()["aperiodic_ohlcv"], **RANGE)
    assert fake_sdk.calls[-1][1]["api_key"] == "saved-key"


def test_preview_true_ignores_the_key(fake_sdk: FakeSDK) -> None:
    run(tools_of(api_key=API_KEY, preview=True)["aperiodic_ohlcv"], **RANGE)
    assert fake_sdk.calls[-1][1]["api_key"] is None
    assert fake_sdk.calls[-1][1]["preview"] is True


def test_preview_false_requires_a_key(fake_sdk: FakeSDK) -> None:
    text = run(tools_of(preview=False)["aperiodic_ohlcv"], **RANGE)
    assert "No Aperiodic API key" in text
    assert PRICING_URL in text
    assert fake_sdk.calls == []


def test_api_refusal_is_returned_as_text(fake_sdk: FakeSDK) -> None:
    fake_sdk.error = aperiodic.APIError(
        "Interval 15s requires an Institutional plan", 403
    )
    text = run(
        tools_of(api_key=API_KEY)["aperiodic_ohlcv"], **{**RANGE, "interval": "15s"}
    )
    assert "Aperiodic API error 403" in text
    assert PRICING_URL in text


def test_preview_refusal_points_to_the_catalog(fake_sdk: FakeSDK) -> None:
    fake_sdk.error = aperiodic.APIError(
        "Requested parameters do not match any available preview data", 400
    )
    text = run(tools_of()["aperiodic_ohlcv"], **RANGE)
    assert PREVIEW_URL in text
    assert "free account key" in text


def test_unknown_column_is_reported(fake_sdk: FakeSDK) -> None:
    fake_sdk.frame = wide_frame(columns=3)
    text = run(
        tools_of(api_key=API_KEY)["aperiodic_metrics"],
        metric="flow",
        columns=["nope"],
        **RANGE,
    )
    assert "Unknown column(s): nope" in text


def test_unexpected_errors_propagate(fake_sdk: FakeSDK) -> None:
    fake_sdk.error = RuntimeError("bug")
    with pytest.raises(RuntimeError, match="bug"):
        run(tools_of(api_key=API_KEY)["aperiodic_ohlcv"], **RANGE)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ({**RANGE, "end_date": "2025-04-30"}, "end_date must be on or after"),
        ({**RANGE, "last_n": 51}, "last_n"),
        ({**RANGE, "exchange": "kraken"}, "exchange"),
        ({**RANGE, "interval": "2h"}, "interval"),
        ({**RANGE, "start_date": "May 1"}, "start_date"),
    ],
)
def test_bad_arguments_are_returned_as_text(
    fake_sdk: FakeSDK, args: dict[str, Any], expected: str
) -> None:
    text = run(tools_of(api_key=API_KEY)["aperiodic_ohlcv"], **args)
    assert text.startswith("Invalid arguments:")
    assert expected in text
    assert fake_sdk.calls == []


def test_oversized_request_is_refused(fake_sdk: FakeSDK) -> None:
    text = run(
        tools_of(api_key=API_KEY, max_bars=1000)["aperiodic_ohlcv"],
        **{
            **RANGE,
            "interval": "1m",
            "start_date": "2025-01-01",
            "end_date": "2025-01-02",
        },
    )
    assert "2,880 1m intervals" in text
    assert fake_sdk.calls == []


def test_estimate_bars() -> None:
    from datetime import date

    assert estimate_bars(date(2025, 5, 1), date(2025, 5, 1), "1h") == 24
    assert estimate_bars(date(2025, 5, 1), date(2025, 5, 2), "1m") == 2880
    assert estimate_bars(date(2025, 5, 1), date(2025, 5, 1), "nonsense") == 0


async def test_async_call(fake_sdk: FakeSDK) -> None:
    tool = tools_of(api_key=API_KEY)["aperiodic_ohlcv"]
    output = await tool.acall(**RANGE)
    assert json.loads(str(output.content))["rows"] == 288


async def test_sync_call_inside_a_running_loop(fake_sdk: FakeSDK) -> None:
    tool = tools_of(api_key=API_KEY)["aperiodic_ohlcv"]
    assert json.loads(run(tool, **RANGE))["rows"] == 288


def test_key_is_never_shown() -> None:
    spec = AperiodicToolSpec(api_key=API_KEY)
    assert API_KEY not in repr(spec)


def test_describe_error_wording() -> None:
    err = aperiodic.APIError("Forbidden", 403)
    assert PRICING_URL in describe_error(err, preview=False)
    assert "rejected" in describe_error(aperiodic.APIError("x", 401), preview=False)
    assert "Rate limited" in describe_error(aperiodic.APIError("x", 429), preview=False)
    assert PREVIEW_URL in describe_error(err, preview=True)
    assert "Could not reach" in describe_error(httpx.ConnectError("off"), preview=False)


# --- symbol search ---------------------------------------------------------------


def symbols_of(result: dict[str, Any]) -> list[tuple[str, str]]:
    return [(m["exchange"], m["symbol"]) for m in result["matches"]]


def search(spec_kwargs: dict[str, Any] | None = None, **args: Any) -> dict[str, Any]:
    return run_json(tools_of(**(spec_kwargs or {}))["aperiodic_symbol_search"], **args)


def test_search_with_key_uses_the_symbol_list(fake_sdk: FakeSDK) -> None:
    result = search({"api_key": API_KEY}, query="TSLA")
    assert "symbol_list" not in result
    assert symbols_of(result)[:3] == [
        ("binance-futures", "perpetual-TSLA-USDT:USDT"),
        ("hyperliquid-perps", "perpetual-XYZ:TSLA-USDC:USDC"),
        ("okx-perps", "perpetual-TSLA-USDT:USDT"),
    ]
    assert result["total"] == 4
    assert result["matches"][0]["first_day"] == "2026-02-01"
    calls = [kw for name, kw in fake_sdk.calls if name == "get_symbols_async"]
    assert len(calls) == 3
    assert all(kw["api_key"] == API_KEY for kw in calls)


def test_search_without_key_uses_public_coverage(fake_sdk: FakeSDK) -> None:
    result = search(query="BTC", exchange="binance-futures")
    assert "get_symbols_async" not in fake_sdk.names()
    assert "public coverage listing" in result["symbol_list"]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("gold", {"perpetual-XAU-USDT:USDT", "perpetual-PAXG-USDT:USDT"}),
        ("S&P 500", {"perpetual-XYZ:SP500-USDC:USDC"}),
        ("btc-usdc", {"perpetual-BTC-USDC:USDC"}),
        ("XYZ:TSLA", {"perpetual-XYZ:TSLA-USDC:USDC"}),
    ],
)
def test_search_understands_queries(
    fake_sdk: FakeSDK, query: str, expected: set[str]
) -> None:
    result = search({"api_key": API_KEY}, query=query)
    assert expected <= {symbol for _, symbol in symbols_of(result)}


def test_search_dated_futures_on_request(fake_sdk: FakeSDK) -> None:
    result = search(
        {"api_key": API_KEY},
        query="BTC",
        exchange="binance-futures",
        include_dated_futures=True,
    )
    assert "future-BTC-USDT:USDT-20250926" in [s for _, s in symbols_of(result)]


def test_search_limit_and_no_match(fake_sdk: FakeSDK) -> None:
    spec = {"api_key": API_KEY}
    limited = search(spec, query="BTC", limit=2)
    assert len(limited["matches"]) == 2
    assert "Showing the best 2" in limited["note"]
    nothing = search(spec, query="ZZZZ")
    assert nothing["matches"] == []
    assert "No symbol matched" in nothing["note"]


def test_search_caches_symbol_lists(fake_sdk: FakeSDK) -> None:
    tool = tools_of(api_key=API_KEY)["aperiodic_symbol_search"]
    run(tool, query="BTC")
    run(tool, query="TSLA")
    assert fake_sdk.names().count("get_symbols_async") == 3
    assert fake_sdk.names().count("get_raw_coverage_async") == 1


def test_search_survives_missing_coverage_with_a_key(fake_sdk: FakeSDK) -> None:
    fake_sdk.coverage_error = aperiodic.APIError("Unavailable", 503)
    result = search({"api_key": API_KEY}, query="TSLA")
    assert result["total"] == 4
    assert "first_day" not in result["matches"][0]


def test_search_without_key_reports_coverage_errors(fake_sdk: FakeSDK) -> None:
    fake_sdk.coverage_error = httpx.ConnectError("offline")
    text = run(tools_of()["aperiodic_symbol_search"], query="TSLA")
    assert "Could not reach Aperiodic" in text


def test_search_bad_arguments(fake_sdk: FakeSDK) -> None:
    text = run(tools_of()["aperiodic_symbol_search"], query="BTC", limit=500)
    assert text.startswith("Invalid arguments:")
    assert fake_sdk.calls == []
