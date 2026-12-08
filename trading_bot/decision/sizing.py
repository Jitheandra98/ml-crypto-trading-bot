"""Position sizing — fixed fractional risk per trade, with a notional cap."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class PositionSize:
    qty: float
    notional: float
    risk_amount: float


def size_position(
    equity: float,
    entry_price: float,
    sl_price: float,
    risk_pct: float = 0.005,
    max_notional_pct: float = 0.25,
) -> PositionSize:
    """Compute order quantity from a fixed-risk percentage of equity.

    qty = (equity * risk_pct) / |entry - sl|
    Notional capped at max_notional_pct * equity.
    """
    if equity <= 0 or entry_price <= 0:
        return PositionSize(0.0, 0.0, 0.0)
    sl_dist = abs(entry_price - sl_price)
    if sl_dist <= 0:
        return PositionSize(0.0, 0.0, 0.0)
    risk_amount = equity * risk_pct
    qty = risk_amount / sl_dist
    notional = qty * entry_price
    cap = equity * max_notional_pct
    if notional > cap:
        qty = cap / entry_price
        notional = cap
        risk_amount = qty * sl_dist
    return PositionSize(qty=qty, notional=notional, risk_amount=risk_amount)
