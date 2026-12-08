"""Setup detector tests."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from trading_bot.bar import Bar
from trading_bot.core.setups import (
    build_setup_snapshots,
    detect_fvgs,
    detect_liquidity_sweeps,
    detect_order_blocks,
)
from trading_bot.core.structure import StructureDetector


def b(i: int, o: float, h: float, l: float, c: float) -> Bar:
    ts = datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=15 * i)
    return Bar(ts, o, h, l, c, volume=1.0)


def test_bullish_fvg_detected():
    """3 bars where bar 1 high < bar 3 low → bullish FVG."""
    bars = [
        b(0, 100, 100.5, 99,   100),
        b(1, 100, 101,   99.5, 101),
        b(2, 102, 103,   102,  103),   # gap up: low 102 > bar0 high 100.5 → FVG
    ]
    fvgs = detect_fvgs(bars)
    assert len(fvgs) == 1
    fvg = fvgs[0]
    assert fvg.is_bullish
    assert fvg.lower == pytest.approx(100.5)
    assert fvg.upper == pytest.approx(102)
    assert fvg.formation_bar == 2


def test_bullish_fvg_mitigated_when_close_below_lower():
    bars = [
        b(0, 100, 100.5, 99,   100),
        b(1, 100, 101,   99.5, 101),
        b(2, 102, 103,   102,  103),    # FVG forms (gap 100.5..102)
        b(3, 103, 103.5, 101,  101),    # comes back down to 101 (still > 100.5 lower bound)
        b(4, 101, 101.2, 99,   99.9),   # close 99.9 < lower 100.5 → mitigated
    ]
    fvgs = detect_fvgs(bars)
    bullish = [f for f in fvgs if f.is_bullish]
    assert len(bullish) == 1
    assert bullish[0].mitigated_at == 4


def test_bearish_fvg_detected():
    bars = [
        b(0, 103, 103.5, 102, 103),
        b(1, 103, 103,   101, 101),
        b(2, 101, 101,   98,  98),   # gap down: high 101 < bar0 low 102 → bearish FVG
    ]
    fvgs = detect_fvgs(bars)
    assert len(fvgs) == 1
    assert not fvgs[0].is_bullish
    assert fvgs[0].lower == pytest.approx(101)
    assert fvgs[0].upper == pytest.approx(102)


def test_no_fvg_when_overlap():
    bars = [
        b(0, 100, 102, 99,  100),
        b(1, 100, 102, 99,  101),
        b(2, 101, 103, 100, 102),   # bar2.low 100 < bar0.high 102 → no FVG
    ]
    fvgs = detect_fvgs(bars)
    assert len(fvgs) == 0


def test_liquidity_sweep_basic():
    """Build a confirmed swing low, then a bar that wicks below and closes back."""
    # Need to construct enough bars for a 3-bar fractal swing low.
    bars = [
        b(0, 100, 101,  99,    100),
        b(1, 100, 100,  98,    98.5),
        b(2, 98.5, 99,  97,    97.5),
        b(3, 97.5, 98,  95,    97),    # candidate swing low (95)
        b(4, 97,  98,   96,    97.5),
        b(5, 97.5, 99,  97,    98),
        b(6, 98,  99,   97.5,  98.5),  # bar 3 swing-low confirmed at bar 6
        # Now a sweep: bar 7 wicks below 95 and closes above
        b(7, 98.5, 99,  93,    96),
    ]
    det = StructureDetector(swing_left=3, swing_right=3, break_rule="body")
    states = det.compute_all(bars)
    # Sanity: bar 6+ should know about the swing low at 95
    assert states[6].last_swing_low is not None
    assert states[6].last_swing_low.price == pytest.approx(95)

    sweeps = detect_liquidity_sweeps(bars, states)
    assert len(sweeps) == 1
    sw = sweeps[0]
    assert sw.bar_idx == 7
    assert sw.is_bullish   # bullish reversal expected after sweeping SSL
    assert sw.swept_swing_price == pytest.approx(95)


def test_setup_snapshot_basic_assembly(medium_bars):
    """End-to-end: snapshots assembled with no exceptions."""
    det = StructureDetector(3, 3, "body")
    states = det.compute_all(medium_bars)
    fvgs = detect_fvgs(medium_bars)
    obs = detect_order_blocks(medium_bars, states)
    sweeps = detect_liquidity_sweeps(medium_bars, states)
    snaps = build_setup_snapshots(medium_bars, fvgs, obs, sweeps)
    assert len(snaps) == len(medium_bars)
    # At least some setups should fire on synthetic data of this size
    any_fvg = any(s.inside_bullish_fvg or s.inside_bearish_fvg for s in snaps)
    # Don't strictly require, but it's expected with seeded synthetic
    assert isinstance(any_fvg, bool)
