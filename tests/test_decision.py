"""Decision layer tests."""
from __future__ import annotations

import pytest

from trading_bot.decision.ev_filter import decide, expected_value
from trading_bot.decision.sizing import size_position


def test_ev_basic():
    # 60% win rate, R:R 2:1 → EV = 0.6*2 - 0.4 = 0.8
    ev = expected_value(p_tp=0.6, p_sl=0.4, p_timeout=0.0, rr=2.0)
    assert ev == pytest.approx(0.8)


def test_decide_rejects_low_p_tp():
    d = decide("LONG", p_tp=0.30, p_sl=0.50, p_timeout=0.20, proposed_rr=3.0)
    assert not d.take_trade
    assert "min" in d.reason.lower()


def test_decide_rejects_low_ev():
    # Even with high P(TP), tiny R:R can fail
    d = decide("LONG", p_tp=0.55, p_sl=0.40, p_timeout=0.05, proposed_rr=0.3,
               ev_threshold=0.20, min_p_tp=0.45)
    # EV = 0.55*0.3 - 0.40 = 0.165 - 0.40 = -0.235 < 0.20
    assert not d.take_trade


def test_decide_accepts_good_setup():
    d = decide("LONG", p_tp=0.55, p_sl=0.35, p_timeout=0.10, proposed_rr=2.5,
               ev_threshold=0.20, min_p_tp=0.45)
    # EV = 0.55*2.5 - 0.35 = 1.375 - 0.35 = 1.025
    assert d.take_trade


def test_sizing_basic():
    sz = size_position(equity=10_000, entry_price=50_000, sl_price=49_000,
                        risk_pct=0.005)
    # Risk = $50; SL distance = $1000 → qty = 0.05
    assert sz.qty == pytest.approx(0.05)
    assert sz.notional == pytest.approx(2500)


def test_sizing_caps_notional():
    sz = size_position(equity=10_000, entry_price=50_000, sl_price=49_999,
                        risk_pct=0.5, max_notional_pct=0.25)
    # Without cap: risk $5000, SL $1 → qty 5000 → notional 250M
    # With 25% cap: notional $2500 → qty 0.05
    assert sz.notional == pytest.approx(2500)
    assert sz.qty == pytest.approx(0.05)


def test_sizing_zero_equity():
    sz = size_position(equity=0, entry_price=100, sl_price=90)
    assert sz.qty == 0


def test_sizing_zero_sl_distance():
    sz = size_position(equity=10_000, entry_price=100, sl_price=100)
    assert sz.qty == 0
