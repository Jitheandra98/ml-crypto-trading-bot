"""Bar — the universal market data unit.

Identical schema for historical and live paths. This is the train/serve identity
guarantee in code form.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class Bar:
    """A single OHLCV bar.

    Frozen + slots = immutable, hashable, memory-efficient. The `timestamp`
    is the bar OPEN time in UTC. All prices are floats.
    """
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    quote_volume: float = 0.0
    trade_count: int = 0

    def __post_init__(self) -> None:
        # Validate basic OHLC sanity. Cheap insurance against feed corruption.
        if not (self.low <= self.open <= self.high and self.low <= self.close <= self.high):
            raise ValueError(
                f"Invalid OHLC bar at {self.timestamp}: "
                f"O={self.open} H={self.high} L={self.low} C={self.close}"
            )
        if self.volume < 0:
            raise ValueError(f"Negative volume at {self.timestamp}: {self.volume}")
        if self.timestamp.tzinfo is None:
            raise ValueError(f"Bar timestamp must be timezone-aware: {self.timestamp}")

    @property
    def hl2(self) -> float:
        return (self.high + self.low) / 2.0

    @property
    def hlc3(self) -> float:
        return (self.high + self.low + self.close) / 3.0

    @property
    def body(self) -> float:
        return abs(self.close - self.open)

    @property
    def range(self) -> float:
        return self.high - self.low

    @property
    def is_bullish(self) -> bool:
        return self.close > self.open

    @property
    def upper_wick(self) -> float:
        return self.high - max(self.open, self.close)

    @property
    def lower_wick(self) -> float:
        return min(self.open, self.close) - self.low


def bars_to_dataframe(bars: Iterable[Bar]) -> pd.DataFrame:
    """Convert a sequence of Bars to a pandas DataFrame indexed by timestamp."""
    rows = [
        {
            "timestamp": b.timestamp,
            "open": b.open,
            "high": b.high,
            "low": b.low,
            "close": b.close,
            "volume": b.volume,
            "quote_volume": b.quote_volume,
            "trade_count": b.trade_count,
        }
        for b in bars
    ]
    if not rows:
        return pd.DataFrame(
            columns=["open", "high", "low", "close", "volume", "quote_volume", "trade_count"]
        )
    df = pd.DataFrame(rows).set_index("timestamp").sort_index()
    return df


def dataframe_to_bars(df: pd.DataFrame) -> list[Bar]:
    """Convert a DataFrame back to a list of Bar objects.

    DataFrame must have either a DatetimeIndex (UTC) or a 'timestamp' column.
    """
    if "timestamp" in df.columns:
        df = df.set_index("timestamp")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a DatetimeIndex or 'timestamp' column")
    if df.index.tz is None:
        df = df.copy()
        df.index = df.index.tz_localize("UTC")

    bars: list[Bar] = []
    for ts, row in df.iterrows():
        bars.append(
            Bar(
                timestamp=ts.to_pydatetime(),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row["volume"]),
                quote_volume=float(row.get("quote_volume", 0.0) or 0.0),
                trade_count=int(row.get("trade_count", 0) or 0),
            )
        )
    return bars


def synthetic_bars(
    n: int,
    start: datetime | None = None,
    bar_minutes: int = 15,
    seed: int = 42,
    start_price: float = 50000.0,
    drift: float = 0.0,
    vol: float = 0.005,
) -> list[Bar]:
    """Generate synthetic OHLCV bars for tests and demos.

    Geometric Brownian motion for price; intra-bar high/low set as +/- a fraction
    of the bar return magnitude. Reproducible via seed.
    """
    rng = np.random.default_rng(seed)
    if start is None:
        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    timestamps = [start + pd.Timedelta(minutes=bar_minutes * i) for i in range(n)]

    log_returns = rng.normal(loc=drift, scale=vol, size=n)
    closes = start_price * np.exp(np.cumsum(log_returns))

    bars: list[Bar] = []
    prev_close = start_price
    for ts, c in zip(timestamps, closes):
        o = prev_close
        # intrabar range scaled by recent move + a noise floor
        rng_h = abs(rng.normal(0, vol * 0.5)) + abs(c - o) / max(c, 1e-9) * 0.8 + 1e-4
        h = max(o, c) * (1 + rng_h)
        l = min(o, c) * (1 - rng_h)
        v = abs(rng.normal(100, 30))
        bars.append(Bar(timestamp=ts, open=o, high=h, low=l, close=float(c), volume=float(v)))
        prev_close = float(c)
    return bars
