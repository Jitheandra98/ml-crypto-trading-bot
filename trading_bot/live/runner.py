"""Live runner — wires together: data feed → structure → setups → features →
model → EV filter → risk → broker.

For safety, this runner only sends orders to a `PaperBroker` by default.
A live broker requires explicit construction by the caller.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from trading_bot.bar import Bar
from trading_bot.core.features import compute_features
from trading_bot.core.setups import (
    build_setup_snapshots,
    detect_fvgs,
    detect_liquidity_sweeps,
    detect_order_blocks,
)
from trading_bot.core.structure import StructureDetector
from trading_bot.decision.ev_filter import decide
from trading_bot.decision.sizing import size_position
from trading_bot.labeling.triple_barrier import (
    is_long_candidate,
    is_short_candidate,
)
from trading_bot.live.oms import BrokerClient, PaperBroker
from trading_bot.live.risk import RiskManager
from trading_bot.model.predict import Predictor

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class LiveContext:
    config: dict
    broker: BrokerClient
    predictor: Predictor
    risk: RiskManager
    detector: StructureDetector
    bars: list[Bar]
    open_position_meta: dict | None = None  # {entry_bar, tp, sl, qty, side}


def step(ctx: LiveContext, new_bar: Bar) -> dict:
    """Advance one bar. Returns a structured event log entry."""
    ctx.bars.append(new_bar)
    state = ctx.detector.update(new_bar)
    ctx.risk.on_bar(new_bar.timestamp.timestamp())

    # Check exit on existing position
    event: dict = {"ts": str(new_bar.timestamp), "bar_close": new_bar.close, "events": []}
    sym = ctx.config["instrument"]["symbol"]

    if ctx.open_position_meta is not None:
        meta = ctx.open_position_meta
        tp_hit = (new_bar.high >= meta["tp"]) if meta["side"] == "BUY" else (new_bar.low <= meta["tp"])
        sl_hit = (new_bar.low <= meta["sl"]) if meta["side"] == "BUY" else (new_bar.high >= meta["sl"])
        time_out = (len(ctx.bars) - 1 - meta["entry_bar"]) >= ctx.config["labeling"]["time_barrier_bars"]
        exit_side = "SELL" if meta["side"] == "BUY" else "BUY"
        if tp_hit and sl_hit:
            # SL wins by convention
            ctx.broker.mark(sym, meta["sl"])
            o = ctx.broker.submit_order(sym, exit_side, meta["qty"], price=meta["sl"], order_type="LIMIT")
            event["events"].append({"type": "EXIT_SL_TIE", "order": o.client_order_id})
            ctx.risk.on_trade_closed(_realized_pnl(meta, meta["sl"]))
            ctx.open_position_meta = None
        elif tp_hit:
            ctx.broker.mark(sym, meta["tp"])
            o = ctx.broker.submit_order(sym, exit_side, meta["qty"], price=meta["tp"], order_type="LIMIT")
            event["events"].append({"type": "EXIT_TP", "order": o.client_order_id})
            ctx.risk.on_trade_closed(_realized_pnl(meta, meta["tp"]))
            ctx.open_position_meta = None
        elif sl_hit:
            ctx.broker.mark(sym, meta["sl"])
            o = ctx.broker.submit_order(sym, exit_side, meta["qty"], price=meta["sl"], order_type="LIMIT")
            event["events"].append({"type": "EXIT_SL", "order": o.client_order_id})
            ctx.risk.on_trade_closed(_realized_pnl(meta, meta["sl"]))
            ctx.open_position_meta = None
        elif time_out:
            ctx.broker.mark(sym, new_bar.close)
            o = ctx.broker.submit_order(sym, exit_side, meta["qty"], price=new_bar.close, order_type="LIMIT")
            event["events"].append({"type": "EXIT_TIMEOUT", "order": o.client_order_id})
            ctx.risk.on_trade_closed(_realized_pnl(meta, new_bar.close))
            ctx.open_position_meta = None

    if ctx.risk.manual_flatten() and ctx.open_position_meta is not None:
        meta = ctx.open_position_meta
        exit_side = "SELL" if meta["side"] == "BUY" else "BUY"
        ctx.broker.mark(sym, new_bar.close)
        o = ctx.broker.submit_order(sym, exit_side, meta["qty"], price=new_bar.close, order_type="LIMIT")
        event["events"].append({"type": "EXIT_FLATTEN", "order": o.client_order_id})
        ctx.risk.on_trade_closed(_realized_pnl(meta, new_bar.close))
        ctx.open_position_meta = None

    # Look for new entry only if flat
    if ctx.open_position_meta is not None:
        return event

    ok, reason = ctx.risk.can_open_new_trade()
    if not ok:
        event["events"].append({"type": "RISK_BLOCK", "reason": reason})
        return event

    # Recompute setup snapshot for the latest bar (we can't avoid recomputing
    # setups across history each bar in this skeleton; production should use
    # incremental detectors).
    states = ctx.detector.compute_all(ctx.bars)
    fvgs = detect_fvgs(ctx.bars)
    obs = detect_order_blocks(ctx.bars, states)
    sweeps = detect_liquidity_sweeps(ctx.bars, states)
    setups = build_setup_snapshots(ctx.bars, fvgs, obs, sweeps)
    s = states[-1]
    ss = setups[-1]
    is_long = is_long_candidate(s, ss)
    is_short = is_short_candidate(s, ss)
    if not (is_long ^ is_short):
        return event
    if s.last_swing_high is None or s.last_swing_low is None:
        return event

    feats = compute_features(
        ctx.bars, states, setups,
        atr_period=ctx.config["features"]["atr_period"],
        bbw_period=ctx.config["features"]["bbw_period"],
        rv_periods=tuple(ctx.config["features"]["realized_vol_periods"]),
        htf_intervals_minutes=tuple(ctx.config["features"]["htf_intervals"]),
        bar_minutes=ctx.config["instrument"]["bar_minutes"],
    )
    feat_row = feats.iloc[[-1]]
    if feat_row.isna().any().any():
        return event

    probs = ctx.predictor.predict(feat_row)[0]
    p_sl, p_tp, p_to = float(probs[0]), float(probs[1]), float(probs[2])

    # Build TP/SL from structure
    a_local = float(feats["atr"].iloc[-1])
    sl_buf = ctx.config["labeling"]["sl_buffer_atr"]
    tp_buf = ctx.config["labeling"]["tp_buffer_atr"]
    if is_long:
        tp = s.last_swing_high.price + tp_buf * a_local
        sl = s.last_swing_low.price - sl_buf * a_local
        side = "BUY"
        rr = (tp - new_bar.close) / max(new_bar.close - sl, 1e-9)
    else:
        tp = s.last_swing_low.price - tp_buf * a_local
        sl = s.last_swing_high.price + sl_buf * a_local
        side = "SELL"
        rr = (new_bar.close - tp) / max(sl - new_bar.close, 1e-9)

    if rr <= 0:
        return event

    dec = decide(
        direction="LONG" if is_long else "SHORT",
        p_tp=p_tp, p_sl=p_sl, p_timeout=p_to,
        proposed_rr=rr,
        ev_threshold=ctx.config["decision"]["ev_threshold"],
        min_p_tp=ctx.config["decision"]["min_predicted_p_tp"],
    )
    if not dec.take_trade:
        event["events"].append({
            "type": "SKIP", "reason": dec.reason,
            "p_tp": p_tp, "ev": dec.expected_value, "rr": rr,
        })
        return event

    sz = size_position(ctx.broker.get_equity(), new_bar.close, sl,
                       risk_pct=ctx.config["decision"]["risk_per_trade_pct"])
    if sz.qty <= 0:
        return event

    ctx.broker.mark(sym, new_bar.close)
    order = ctx.broker.submit_order(sym, side, sz.qty, price=new_bar.close, order_type="LIMIT")
    if order.status != "FILLED":
        event["events"].append({"type": "ORDER_REJECTED", "side": side})
        return event

    ctx.open_position_meta = {
        "entry_bar": len(ctx.bars) - 1,
        "side": side,
        "qty": sz.qty,
        "entry_price": new_bar.close,
        "tp": tp,
        "sl": sl,
    }
    event["events"].append({
        "type": "ENTER", "side": side, "qty": sz.qty,
        "entry": new_bar.close, "tp": tp, "sl": sl,
        "p_tp": p_tp, "ev": dec.expected_value, "rr": rr,
    })
    return event


def _realized_pnl(meta: dict, exit_price: float) -> float:
    diff = exit_price - meta["entry_price"]
    if meta["side"] == "SELL":
        diff = -diff
    return diff * meta["qty"]
