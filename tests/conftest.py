"""Shared test fixtures."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from trading_bot.bar import Bar, synthetic_bars


@pytest.fixture
def small_bars() -> list[Bar]:
    """20 bars — enough to test small-window logic but trivial to inspect."""
    return synthetic_bars(n=20, seed=1)


@pytest.fixture
def medium_bars() -> list[Bar]:
    return synthetic_bars(n=300, seed=7)


@pytest.fixture
def large_bars() -> list[Bar]:
    return synthetic_bars(n=2000, seed=13)


@pytest.fixture
def hand_crafted_zigzag_bars() -> list[Bar]:
    """A clean zigzag with obvious swing points: peak-trough-peak-trough.

    Each "leg" is several bars so the 3-bar fractal will catch it.
    Pattern: rise 5 bars to a peak, fall 5 bars to a trough, repeat.
    """
    bars: list[Bar] = []
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    price = 100.0
    legs = [
        (105, 5),   # up to 105 over 5 bars
        (95,  5),
        (110, 5),
        (90,  5),
        (115, 5),
        (85,  5),
    ]
    bar_idx = 0
    cur = price
    for target, n in legs:
        for i in range(1, n + 1):
            new = cur + (target - cur) * (i / n)
            o = cur
            c = new
            h = max(o, c) + 0.1
            l = min(o, c) - 0.1
            ts = start.replace() if bar_idx == 0 else (
                bars[-1].timestamp + (bars[-1].timestamp - bars[-2].timestamp) if len(bars) >= 2
                else start.replace()
            )
            from datetime import timedelta
            ts = start + timedelta(minutes=15 * bar_idx)
            bars.append(Bar(ts, o, h, l, c, volume=10.0))
            cur = c
            bar_idx += 1
    return bars
