"""Minimal monitoring API — exposes bot state as JSON.

Run with: uvicorn trading_bot.monitoring.api:app --port 8000
Inject the live context via app.state.ctx after construction.
"""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI

app = FastAPI(title="trading_bot monitor", version="0.1.0")


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok"}


@app.get("/state")
def state() -> dict[str, Any]:
    ctx = getattr(app.state, "ctx", None)
    if ctx is None:
        return {"error": "ctx not initialized"}
    risk_ok, risk_reason = ctx.risk.can_open_new_trade()
    last_bar = ctx.bars[-1] if ctx.bars else None
    return {
        "equity": ctx.broker.get_equity(),
        "open_position": ctx.open_position_meta,
        "risk_ok": risk_ok,
        "risk_reason": risk_reason,
        "last_bar_ts": str(last_bar.timestamp) if last_bar else None,
        "last_bar_close": last_bar.close if last_bar else None,
        "n_bars_seen": len(ctx.bars),
    }
