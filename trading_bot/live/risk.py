"""Risk layer — hard kill switches between the model decision and the broker.

This is the last line of defense. It refuses to send orders when any limit
is breached.
"""
from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class RiskLimits:
    daily_loss_pct: float = 0.03
    consecutive_loss_limit: int = 5
    rolling_dd_pct: float = 0.10
    rolling_window_days: int = 30
    ws_gap_seconds_limit: int = 300
    halt_file: Path = field(default_factory=lambda: Path("HALT"))
    flatten_file: Path = field(default_factory=lambda: Path("FLATTEN"))


class RiskManager:
    def __init__(self, initial_equity: float, limits: RiskLimits | None = None):
        self.initial_equity = initial_equity
        self.equity = initial_equity
        self.limits = limits or RiskLimits()

        self._daily_start_equity = initial_equity
        self._current_day: str = self._today_key()
        self._consecutive_losses = 0
        self._equity_history: deque[tuple[float, float]] = deque(maxlen=10000)  # (ts, eq)
        self._equity_history.append((time.time(), initial_equity))

        self._last_bar_ts: float | None = None

    @staticmethod
    def _today_key() -> str:
        return datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")

    def on_bar(self, bar_ts_unix: float) -> None:
        self._last_bar_ts = bar_ts_unix

    def on_trade_closed(self, pnl: float) -> None:
        self.equity += pnl
        self._equity_history.append((time.time(), self.equity))
        if pnl < 0:
            self._consecutive_losses += 1
        else:
            self._consecutive_losses = 0
        # Day rollover
        today = self._today_key()
        if today != self._current_day:
            self._daily_start_equity = self.equity
            self._current_day = today

    # --------------------------- gates ---------------------------

    def _daily_loss_breached(self) -> bool:
        loss = (self.equity - self._daily_start_equity) / max(self._daily_start_equity, 1e-9)
        return loss <= -self.limits.daily_loss_pct

    def _rolling_dd_breached(self) -> bool:
        if not self._equity_history:
            return False
        cutoff = time.time() - self.limits.rolling_window_days * 86400
        recent = [eq for ts, eq in self._equity_history if ts >= cutoff]
        if not recent:
            return False
        peak = max(recent)
        dd = (self.equity - peak) / max(peak, 1e-9)
        return dd <= -self.limits.rolling_dd_pct

    def _consecutive_losses_breached(self) -> bool:
        return self._consecutive_losses >= self.limits.consecutive_loss_limit

    def _ws_gap_breached(self) -> bool:
        if self._last_bar_ts is None:
            return False
        return (time.time() - self._last_bar_ts) > self.limits.ws_gap_seconds_limit

    def _manual_halt(self) -> bool:
        return self.limits.halt_file.exists()

    def manual_flatten(self) -> bool:
        return self.limits.flatten_file.exists()

    def can_open_new_trade(self) -> tuple[bool, str]:
        """Return (allowed, reason). 'ok' if allowed."""
        if self._manual_halt():
            return False, "manual HALT file present"
        if self._daily_loss_breached():
            return False, f"daily loss breach (>= {self.limits.daily_loss_pct:.1%})"
        if self._rolling_dd_breached():
            return False, f"rolling DD breach (>= {self.limits.rolling_dd_pct:.1%})"
        if self._consecutive_losses_breached():
            return False, f"{self._consecutive_losses} consecutive losses"
        if self._ws_gap_breached():
            return False, "websocket gap exceeded"
        return True, "ok"
