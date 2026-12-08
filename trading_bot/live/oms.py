"""Order management system — broker abstraction.

Provides a `BrokerClient` protocol and a `PaperBroker` implementation suitable
for development and dry-runs. A real Binance client (or ccxt) implementing the
same protocol is the live drop-in.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(slots=True)
class Order:
    client_order_id: str
    symbol: str
    side: str       # "BUY" | "SELL"
    qty: float
    price: float | None      # None for MARKET
    order_type: str = "LIMIT"
    status: str = "NEW"      # NEW | FILLED | CANCELED | REJECTED
    filled_qty: float = 0.0
    avg_fill_price: float = 0.0


@dataclass(slots=True)
class Position:
    symbol: str
    qty: float = 0.0          # signed: positive long, negative short
    avg_price: float = 0.0


class BrokerClient(Protocol):
    def submit_order(self, symbol: str, side: str, qty: float,
                     price: float | None = None, order_type: str = "LIMIT") -> Order: ...
    def cancel_order(self, client_order_id: str) -> bool: ...
    def get_position(self, symbol: str) -> Position: ...
    def get_equity(self) -> float: ...


class PaperBroker:
    """In-memory broker for paper trading and tests.

    Limit orders fill immediately at the requested price (no realistic
    queue modeling — that's the backtester's job). Market orders fill at
    the last bar close passed via `mark`.
    """

    def __init__(self, starting_equity: float = 10_000.0):
        self.equity = starting_equity
        self._orders: dict[str, Order] = {}
        self._positions: dict[str, Position] = {}
        self._mark_prices: dict[str, float] = {}

    def mark(self, symbol: str, price: float) -> None:
        self._mark_prices[symbol] = price

    def submit_order(
        self, symbol: str, side: str, qty: float,
        price: float | None = None, order_type: str = "LIMIT",
    ) -> Order:
        coid = uuid.uuid4().hex
        if order_type == "MARKET":
            fill_price = self._mark_prices.get(symbol)
            if fill_price is None:
                order = Order(coid, symbol, side, qty, price, order_type, status="REJECTED")
                self._orders[coid] = order
                return order
        else:
            fill_price = price
        if fill_price is None or fill_price <= 0:
            order = Order(coid, symbol, side, qty, price, order_type, status="REJECTED")
            self._orders[coid] = order
            return order
        order = Order(
            coid, symbol, side, qty, price, order_type,
            status="FILLED", filled_qty=qty, avg_fill_price=fill_price,
        )
        self._apply_fill(order)
        self._orders[coid] = order
        return order

    def _apply_fill(self, order: Order) -> None:
        pos = self._positions.setdefault(order.symbol, Position(order.symbol))
        signed_qty = order.filled_qty if order.side == "BUY" else -order.filled_qty
        new_qty = pos.qty + signed_qty
        if pos.qty == 0:
            pos.avg_price = order.avg_fill_price
        elif (pos.qty > 0) == (signed_qty > 0):
            # adding to position
            pos.avg_price = (pos.avg_price * pos.qty + order.avg_fill_price * signed_qty) / new_qty
        else:
            # closing or flipping
            realized = (order.avg_fill_price - pos.avg_price) * (-signed_qty if pos.qty > 0 else signed_qty)
            self.equity += realized
            if (pos.qty > 0 and new_qty < 0) or (pos.qty < 0 and new_qty > 0):
                pos.avg_price = order.avg_fill_price
        pos.qty = new_qty

    def cancel_order(self, client_order_id: str) -> bool:
        o = self._orders.get(client_order_id)
        if o is None or o.status not in ("NEW",):
            return False
        o.status = "CANCELED"
        return True

    def get_position(self, symbol: str) -> Position:
        return self._positions.get(symbol, Position(symbol))

    def get_equity(self) -> float:
        return self.equity
