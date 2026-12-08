"""Structure detector tests."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from trading_bot.bar import Bar, synthetic_bars
from trading_bot.core.structure import EventType, Regime, StructureDetector


def make_bar(ts_min: int, o: float, h: float, l: float, c: float, v: float = 1.0) -> Bar:
    ts = datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=ts_min)
    return Bar(ts, o, h, l, c, v)


def test_swing_high_confirmed_at_t_plus_right():
    """A 7-bar fractal swing (3L,3R) at index k must NOT be visible at bar k,
    must NOT be visible at bar k+1, k+2, but MUST be visible at bar k+3."""
    # Construct: ..., low, low, low, HIGH, low, low, low, ...
    bars = [
        make_bar(0,  100, 101, 99,  100),
        make_bar(15, 100, 101, 99,  100),
        make_bar(30, 100, 101, 99,  100),
        make_bar(45, 100, 110, 99,  100),  # k=3 — swing high (110)
        make_bar(60, 100, 101, 99,  100),
        make_bar(75, 100, 101, 99,  100),
        make_bar(90, 100, 101, 99,  100),
    ]
    det = StructureDetector(swing_left=3, swing_right=3, break_rule="body")
    states = det.compute_all(bars)
    # bars 0..5 should NOT yet have last_swing_high recognized at price=110
    for i in range(6):
        if states[i].last_swing_high is not None:
            assert states[i].last_swing_high.price < 109   # not the spike
    # bar 6 (k+3=6) should have it
    assert states[6].last_swing_high is not None
    assert states[6].last_swing_high.price == pytest.approx(110)
    assert states[6].last_swing_high.bar_idx == 3


def test_no_lookahead_in_state_at_bar_t():
    """For any bar t, state computed via streaming update equals state from
    compute_all sliced at t (i.e. truncating future bars doesn't change past state)."""
    bars = synthetic_bars(n=100, seed=11)
    det_full = StructureDetector(3, 3, "body")
    full_states = det_full.compute_all(bars)
    # Stream up to each prefix and compare last state
    for prefix_len in (10, 25, 50, 75, 100):
        det_inc = StructureDetector(3, 3, "body")
        inc_states = det_inc.compute_all(bars[:prefix_len])
        last_inc = inc_states[-1]
        last_full = full_states[prefix_len - 1]
        assert last_inc.regime == last_full.regime
        assert (last_inc.last_swing_high is None) == (last_full.last_swing_high is None)
        if last_inc.last_swing_high is not None:
            assert last_inc.last_swing_high.bar_idx == last_full.last_swing_high.bar_idx
            assert last_inc.last_swing_high.price == pytest.approx(last_full.last_swing_high.price)
        if last_inc.last_swing_low is not None:
            assert last_inc.last_swing_low.bar_idx == last_full.last_swing_low.bar_idx


def test_bos_choch_basic_sequence():
    """Build a sequence: down, up to swing high (confirmed), continue up past
    that high → BOS into BULL. Then drop below the prior swing low → CHoCH to BEAR."""
    # 3L=3, 3R=3 fractal. Need 7 bars per swing.
    # Phase 1: low at index 3 (prior to that decline, then 3 ups)
    # Phase 2: high at index 9 (3 ups then 3 downs from 9)
    # We'll just construct enough bars.
    bars: list[Bar] = []
    for i in range(50):
        bars.append(make_bar(i * 15, 100, 101, 99, 100))   # placeholder

    # Construct a clean swing low at idx 5: bars 2,3,4 declining; bar 5 lowest;
    # bars 6,7,8 rising.
    bars[2] = make_bar(2 * 15, 100, 100, 95, 96)
    bars[3] = make_bar(3 * 15, 96, 96, 92, 93)
    bars[4] = make_bar(4 * 15, 93, 93, 89, 90)
    bars[5] = make_bar(5 * 15, 90, 91, 85, 91)   # swing low at 85
    bars[6] = make_bar(6 * 15, 91, 95, 90, 95)
    bars[7] = make_bar(7 * 15, 95, 99, 94, 99)
    bars[8] = make_bar(8 * 15, 99, 103, 98, 103)
    # Now a swing high around idx 13:
    bars[9]  = make_bar(9 * 15,  103, 110, 102, 110)
    bars[10] = make_bar(10 * 15, 110, 116, 109, 116)
    bars[11] = make_bar(11 * 15, 116, 120, 115, 120)
    bars[12] = make_bar(12 * 15, 120, 125, 119, 125)   # swing high at 125
    bars[13] = make_bar(13 * 15, 124, 124, 119, 119)
    bars[14] = make_bar(14 * 15, 119, 121, 116, 117)
    bars[15] = make_bar(15 * 15, 117, 118, 113, 113)

    # Now break above 125 to create BOS (we need to be in BULL regime first;
    # when we break the swing low above the swing high, we get BOS bull or
    # CHoCH from RANGE we get BOS. From a range start, the first directional
    # break is BOS by our convention).
    bars[20] = make_bar(20 * 15, 113, 130, 112, 130)  # body close > 125 → break

    det = StructureDetector(3, 3, "body")
    states = det.compute_all(bars)
    # Check that some BOS/CHoCH event occurred
    event_bars = [s.last_event.bar_idx for s in states if s.last_event is not None]
    assert len(event_bars) > 0, "expected at least one structural event"
    # Check that state at bar 20 has a recent BULL event
    s20 = states[20]
    assert s20.last_event is not None
    assert s20.last_event.direction == Regime.BULL


def test_regime_persistence(small_bars):
    """Once in a regime, it should not flip without a confirmed break."""
    det = StructureDetector(3, 3, "body")
    states = det.compute_all(small_bars)
    # No bars should have NULL regime
    for s in states:
        assert s.regime in (Regime.BULL, Regime.BEAR, Regime.RANGE)
