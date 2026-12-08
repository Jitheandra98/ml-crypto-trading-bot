"""Bar tests."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from trading_bot.bar import Bar, bars_to_dataframe, dataframe_to_bars, synthetic_bars


def test_bar_validates_ohlc():
    ts = datetime(2024, 1, 1, tzinfo=timezone.utc)
    Bar(ts, 100, 110, 90, 105, 1.0)   # valid

    with pytest.raises(ValueError):
        Bar(ts, 100, 90, 95, 105, 1.0)   # high < open
    with pytest.raises(ValueError):
        Bar(ts, 100, 110, 95, 90, 1.0)   # close < low
    with pytest.raises(ValueError):
        Bar(ts, 100, 110, 90, 105, -1.0)  # negative volume


def test_bar_requires_tz():
    naive = datetime(2024, 1, 1)   # no tz
    with pytest.raises(ValueError):
        Bar(naive, 100, 110, 90, 105, 1.0)


def test_bar_properties():
    ts = datetime(2024, 1, 1, tzinfo=timezone.utc)
    b = Bar(ts, 100, 110, 90, 105, 1.0)
    assert b.range == 20
    assert b.body == 5
    assert b.is_bullish
    assert b.upper_wick == 5
    assert b.lower_wick == 10


def test_dataframe_roundtrip():
    bars = synthetic_bars(n=50, seed=3)
    df = bars_to_dataframe(bars)
    bars2 = dataframe_to_bars(df)
    assert len(bars) == len(bars2)
    for a, b in zip(bars, bars2):
        assert a.timestamp == b.timestamp
        assert a.open == pytest.approx(b.open)
        assert a.close == pytest.approx(b.close)


def test_synthetic_bars_reproducible():
    a = synthetic_bars(n=100, seed=42)
    b = synthetic_bars(n=100, seed=42)
    for x, y in zip(a, b):
        assert x.close == y.close
