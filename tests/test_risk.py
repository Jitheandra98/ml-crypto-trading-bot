"""Risk manager tests."""
from __future__ import annotations

from pathlib import Path

import pytest

from trading_bot.live.risk import RiskLimits, RiskManager


def test_initial_state_allows_trades():
    rm = RiskManager(initial_equity=10_000)
    ok, reason = rm.can_open_new_trade()
    assert ok
    assert reason == "ok"


def test_consecutive_losses_blocks():
    rm = RiskManager(10_000, RiskLimits(consecutive_loss_limit=3))
    rm.on_trade_closed(-50)
    rm.on_trade_closed(-50)
    ok, _ = rm.can_open_new_trade()
    assert ok   # only 2 losses
    rm.on_trade_closed(-50)
    ok, reason = rm.can_open_new_trade()
    assert not ok
    assert "consecutive" in reason


def test_winning_trade_resets_streak():
    rm = RiskManager(10_000, RiskLimits(consecutive_loss_limit=3))
    rm.on_trade_closed(-50)
    rm.on_trade_closed(-50)
    rm.on_trade_closed(+100)   # reset
    rm.on_trade_closed(-50)
    rm.on_trade_closed(-50)
    ok, _ = rm.can_open_new_trade()
    assert ok


def test_daily_loss_limit_blocks():
    rm = RiskManager(10_000, RiskLimits(daily_loss_pct=0.03))
    # Lose 4% in a day
    rm.on_trade_closed(-400)
    ok, reason = rm.can_open_new_trade()
    assert not ok
    assert "daily" in reason


def test_manual_halt(tmp_path: Path):
    halt = tmp_path / "HALT"
    rm = RiskManager(10_000, RiskLimits(halt_file=halt))
    ok, _ = rm.can_open_new_trade()
    assert ok
    halt.touch()
    ok, reason = rm.can_open_new_trade()
    assert not ok
    assert "manual" in reason.lower()
