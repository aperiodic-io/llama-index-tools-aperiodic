"""A fake ``aperiodic`` SDK, so unit tests never touch the network."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aperiodic
import numpy as np
import pandas as pd
import pytest

API_KEY = "test-key-123"


@pytest.fixture(autouse=True)
def _no_ambient_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Neither an environment key nor a key saved by aperiodic.login() leaks in."""
    monkeypatch.delenv("APERIODIC_API_KEY", raising=False)
    monkeypatch.setenv("APERIODIC_CONFIG_DIR", str(tmp_path / "aperiodic-config"))


def ohlcv_frame(rows: int = 288, start: str = "2025-05-01") -> pd.DataFrame:
    time = pd.date_range(start, periods=rows, freq="5min")
    close = 100.0 + np.arange(rows, dtype="float64")
    return pd.DataFrame(
        {
            "time": time,
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(rows, 2.0),
            "volume_notional": close * 2.0,
        }
    )


def wide_frame(columns: int = 12, rows: int = 24) -> pd.DataFrame:
    data: dict[str, Any] = {
        "time": pd.date_range("2025-05-01", periods=rows, freq="1h"),
    }
    for index in range(columns):
        data[f"col_{index}"] = np.linspace(index, index + 1, rows, dtype="float32")
    return pd.DataFrame(data)


SYMBOLS = {
    "binance-futures": [
        "perpetual-BTC-USDT:USDT",
        "perpetual-BTC-USDC:USDC",
        "perpetual-BTCDOM-USDT:USDT",
        "perpetual-TSLA-USDT:USDT",
        "perpetual-XAU-USDT:USDT",
        "perpetual-PAXG-USDT:USDT",
        "perpetual-1000PEPE-USDT:USDT",
        "perpetual-LUNA-BUSD:BUSD",
        "future-BTC-USDT:USDT-20250926",
    ],
    "okx-perps": [
        "perpetual-BTC-USDT:USDT",
        "perpetual-BTC-USD:BTC",
        "perpetual-TSLA-USDT:USDT",
    ],
    "hyperliquid-perps": [
        "perpetual-BTC-USDC:USDC",
        "perpetual-XYZ:TSLA-USDC:USDC",
        "perpetual-CASH:TSLA-USDT0:USDT0",
        "perpetual-XYZ:GOLD-USDC:USDC",
        "perpetual-XYZ:SP500-USDC:USDC",
    ],
}


def coverage_listing() -> dict[str, Any]:
    """The shape of ``aperiodic.get_raw_coverage()``; one symbol is left out."""

    def days(first: str, last: str = "2026-11-25") -> dict[str, Any]:
        return {"first": first, "last": last, "days": 1}

    trades: dict[str, dict[str, Any]] = {
        "binance-futures": {
            "perpetual-BTC-USDT:USDT": days("2020-01-01"),
            "perpetual-BTC-USDC:USDC": days("2024-02-01"),
            "perpetual-BTCDOM-USDT:USDT": days("2021-09-01"),
            "perpetual-TSLA-USDT:USDT": days("2026-02-01"),
            "perpetual-XAU-USDT:USDT": days("2026-01-01"),
            "perpetual-PAXG-USDT:USDT": days("2025-04-01"),
            "perpetual-1000PEPE-USDT:USDT": days("2023-05-01"),
            "perpetual-LUNA-BUSD:BUSD": days("2022-01-01", "2022-05-12"),
        },
        "okx-perps": {
            "perpetual-BTC-USDT:USDT": days("2019-09-01"),
            "perpetual-BTC-USD:BTC": days("2019-09-01"),
            "perpetual-TSLA-USDT:USDT": days("2026-03-01"),
        },
        "hyperliquid-perps": {
            "perpetual-BTC-USDC:USDC": days("2025-01-01"),
            "perpetual-XYZ:TSLA-USDC:USDC": days("2026-01-01"),
            "perpetual-CASH:TSLA-USDT0:USDT0": days("2026-02-01", "2026-07-02"),
            "perpetual-XYZ:GOLD-USDC:USDC": days("2026-01-01"),
            "perpetual-XYZ:SP500-USDC:USDC": days("2026-01-01"),
        },
    }
    quotes = {"binance-futures": {"perpetual-BTC-USDT:USDT": days("2019-12-31")}}
    return {
        "schema_version": 1,
        "coverage": {"datasets": {"trades": trades, "quotes": quotes}},
    }


@dataclass
class FakeSDK:
    """Stand-ins for the SDK's async functions, recording each call."""

    frame: pd.DataFrame = field(default_factory=ohlcv_frame)
    error: Exception | None = None
    coverage_error: Exception | None = None
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    async def _data(self, name: str, kwargs: dict[str, Any]) -> pd.DataFrame:
        self.calls.append((name, kwargs))
        if self.error is not None:
            raise self.error
        return self.frame.copy()

    async def get_ohlcv_async(self, **kwargs: Any) -> pd.DataFrame:
        return await self._data("get_ohlcv_async", kwargs)

    async def get_derivative_metrics_async(self, **kwargs: Any) -> pd.DataFrame:
        return await self._data("get_derivative_metrics_async", kwargs)

    async def get_metrics_async(self, **kwargs: Any) -> pd.DataFrame:
        return await self._data("get_metrics_async", kwargs)

    async def get_symbols_async(self, **kwargs: Any) -> list[str]:
        self.calls.append(("get_symbols_async", kwargs))
        if self.error is not None:
            raise self.error
        return list(SYMBOLS[kwargs["exchange"]])

    async def get_raw_coverage_async(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("get_raw_coverage_async", kwargs))
        if self.coverage_error is not None:
            raise self.coverage_error
        return coverage_listing()

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]


@pytest.fixture
def fake_sdk(monkeypatch: pytest.MonkeyPatch) -> FakeSDK:
    fake = FakeSDK()
    for name in (
        "get_ohlcv_async",
        "get_derivative_metrics_async",
        "get_metrics_async",
        "get_symbols_async",
        "get_raw_coverage_async",
    ):
        monkeypatch.setattr(aperiodic, name, getattr(fake, name))
    return fake
