"""Event-driven backtester.

Walks bars in time order. For each bar, queries the structure/setup state +
features, runs the model, applies the EV filter, and (if trading) opens a
position. Open positions are checked against TP/SL on each subsequent bar.

Realism modeled:
  * Entry at bar close + slippage (taker-style adverse fill)
  * TP/SL fills at the level + slippage
  * Taker fee on entry AND exit
  * "Both hit same bar" tie-break: SL wins (matches labeling convention)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from trading_bot.bar import Bar
from trading_bot.core.features import atr_series
from trading_bot.core.setups import SetupSnapshot
from trading_bot.core.structure import StructureState
from trading_bot.decision.ev_filter import TradeDecision, decide
from trading_bot.decision.sizing import size_position
from trading_bot.labeling.triple_barrier import is_long_candidate, is_short_candidate

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Trade:
    entry_bar: int
    direction: str
    entry_price: float
    tp_price: float
    sl_price: float
    qty: float
    notional: float
    risk_amount: float
    decision: TradeDecision
    exit_bar: int | None = None
    exit_price: float | None = None
    exit_reason: str | None = None  # "TP" | "SL" | "TIMEOUT"
    pnl: float | None = None
    r_multiple: float | None = None
    fees_paid: float = 0.0


@dataclass(slots=True)
class BacktestResult:
    trades: list[Trade]
    equity_curve: pd.Series          # indexed by bar timestamp
    metrics: dict[str, float]


def _slippage(atr: float, mult: float) -> float:
    return atr * mult


def run_backtest(
    bars: Sequence[Bar],
    states: Sequence[StructureState],
    setups: Sequence[SetupSnapshot],
    features: pd.DataFrame,
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    config: dict,
) -> BacktestResult:
    """Run a single-symbol backtest.

    `predict_fn(features_for_one_row_df) -> np.ndarray of shape (1, 3)` returns
    [P(SL), P(TP), P(timeout)].
    """
    n = len(bars)
    if not (len(states) == n == len(setups)):
        raise ValueError("bars, states, setups must be same length")

    # Config
    label_cfg = config["labeling"]
    decision_cfg = config["decision"]
    bt_cfg = config["backtest"]

    time_barrier = label_cfg["time_barrier_bars"]
    sl_buf = label_cfg["sl_buffer_atr"]
    tp_buf = label_cfg["tp_buffer_atr"]
    tie_break = label_cfg["tie_break"]

    ev_thresh = decision_cfg["ev_threshold"]
    min_p_tp = decision_cfg["min_predicted_p_tp"]
    risk_pct = decision_cfg["risk_per_trade_pct"]

    fee = bt_cfg["taker_fee_pct"]
    slip_mult = bt_cfg["slippage_atr_mult"]
    equity = bt_cfg["initial_equity"]

    atr = atr_series(bars, period=config["features"]["atr_period"])

    trades: list[Trade] = []
    open_trade: Trade | None = None
    equity_history: list[tuple[pd.Timestamp, float]] = []

    for t in range(n):
        bar = bars[t]
        # 1. If there is an open trade, check exit on this bar.
        if open_trade is not None and t > open_trade.entry_bar:
            tr = open_trade
            tp_hit = (bar.high >= tr.tp_price) if tr.direction == "LONG" else (bar.low <= tr.tp_price)
            sl_hit = (bar.low <= tr.sl_price) if tr.direction == "LONG" else (bar.high >= tr.sl_price)
            slip = _slippage(atr[t], slip_mult)
            exited = False
            if tp_hit and sl_hit:
                # Conservative tie-break: SL wins (matches labeling)
                if tie_break == "sl":
                    exit_px = tr.sl_price - slip if tr.direction == "LONG" else tr.sl_price + slip
                    tr.exit_reason = "SL"
                else:
                    exit_px = tr.tp_price - slip if tr.direction == "LONG" else tr.tp_price + slip
                    tr.exit_reason = "TP"
                exited = True
            elif tp_hit:
                exit_px = tr.tp_price - slip if tr.direction == "LONG" else tr.tp_price + slip
                tr.exit_reason = "TP"
                exited = True
            elif sl_hit:
                exit_px = tr.sl_price - slip if tr.direction == "LONG" else tr.sl_price + slip
                tr.exit_reason = "SL"
                exited = True
            elif (t - tr.entry_bar) >= time_barrier:
                # Timeout — exit at this bar's close
                exit_px = bar.close
                tr.exit_reason = "TIMEOUT"
                exited = True

            if exited:
                tr.exit_bar = t
                tr.exit_price = exit_px
                pnl_raw = (exit_px - tr.entry_price) * tr.qty
                if tr.direction == "SHORT":
                    pnl_raw = -pnl_raw
                exit_fee = fee * exit_px * tr.qty
                tr.fees_paid += exit_fee
                tr.pnl = pnl_raw - exit_fee
                tr.r_multiple = tr.pnl / tr.risk_amount if tr.risk_amount > 0 else 0.0
                equity += tr.pnl
                trades.append(tr)
                open_trade = None

        # 2. If no open trade, look for a new candidate.
        if open_trade is None:
            s = states[t]
            ss = setups[t]
            is_long = is_long_candidate(s, ss)
            is_short = is_short_candidate(s, ss)
            if (is_long ^ is_short) and s.last_swing_high is not None and s.last_swing_low is not None:
                a = atr[t] if atr[t] > 0 else 1e-9
                entry_raw = bar.close
                slip = _slippage(a, slip_mult)
                if is_long:
                    direction = "LONG"
                    tp = s.last_swing_high.price + tp_buf * a
                    sl = s.last_swing_low.price - sl_buf * a
                    entry_px = entry_raw + slip   # adverse fill
                    tp_dist = tp - entry_px
                    sl_dist = entry_px - sl
                else:
                    direction = "SHORT"
                    tp = s.last_swing_low.price - tp_buf * a
                    sl = s.last_swing_high.price + sl_buf * a
                    entry_px = entry_raw - slip
                    tp_dist = entry_px - tp
                    sl_dist = sl - entry_px

                if tp_dist <= 0 or sl_dist <= 0:
                    pass  # degenerate, skip
                else:
                    rr = tp_dist / sl_dist
                    # Predict
                    if features.index[t] != bar.timestamp:
                        # safety check; features index should match bars
                        raise RuntimeError(
                            f"feature index mismatch at t={t}: {features.index[t]} vs {bar.timestamp}"
                        )
                    feat_row = features.iloc[[t]]
                    if feat_row.isna().any().any():
                        # skip — bootstrap window
                        pass
                    else:
                        probs = predict_fn(feat_row)[0]
                        p_sl, p_tp, p_to = float(probs[0]), float(probs[1]), float(probs[2])
                        dec = decide(
                            direction=direction,
                            p_tp=p_tp, p_sl=p_sl, p_timeout=p_to,
                            proposed_rr=rr,
                            ev_threshold=ev_thresh,
                            min_p_tp=min_p_tp,
                        )
                        if dec.take_trade:
                            sz = size_position(equity, entry_px, sl, risk_pct=risk_pct)
                            if sz.qty > 0:
                                entry_fee = fee * entry_px * sz.qty
                                open_trade = Trade(
                                    entry_bar=t,
                                    direction=direction,
                                    entry_price=entry_px,
                                    tp_price=tp,
                                    sl_price=sl,
                                    qty=sz.qty,
                                    notional=sz.notional,
                                    risk_amount=sz.risk_amount,
                                    decision=dec,
                                    fees_paid=entry_fee,
                                )
                                equity -= entry_fee  # immediately deduct entry fee

        equity_history.append((pd.Timestamp(bar.timestamp), equity + (
            (bar.close - open_trade.entry_price) * open_trade.qty * (1 if open_trade.direction == "LONG" else -1)
            if open_trade is not None else 0.0
        )))

    eq_series = pd.Series(
        [v for _, v in equity_history],
        index=pd.DatetimeIndex([ts for ts, _ in equity_history]),
        name="equity",
    )
    metrics = compute_metrics(trades, eq_series, bt_cfg["initial_equity"])
    return BacktestResult(trades=trades, equity_curve=eq_series, metrics=metrics)


def compute_metrics(trades: list[Trade], equity: pd.Series, initial: float) -> dict[str, float]:
    if not trades:
        return {
            "n_trades": 0, "hit_rate": 0.0, "avg_r": 0.0,
            "profit_factor": 0.0, "sharpe": 0.0, "sortino": 0.0,
            "max_drawdown_pct": 0.0, "final_equity": float(equity.iloc[-1]) if len(equity) > 0 else initial,
            "total_return_pct": 0.0, "expectancy_r": 0.0,
        }
    rs = np.array([t.r_multiple for t in trades if t.r_multiple is not None])
    wins = rs[rs > 0]
    losses = rs[rs <= 0]
    hit_rate = float(len(wins) / len(rs)) if len(rs) else 0.0
    avg_r = float(rs.mean()) if len(rs) else 0.0
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() < 0 else float("inf") if len(wins) else 0.0
    expectancy = avg_r

    # Sharpe / Sortino on per-bar equity returns
    eq = equity.values
    rets = np.diff(eq) / np.maximum(eq[:-1], 1e-12)
    if len(rets) > 1 and rets.std(ddof=0) > 0:
        # Annualize assuming 15m bars on a 24/7 market: 96 bars/day * 365
        bars_per_year = 96 * 365
        sharpe = float(rets.mean() / rets.std(ddof=0) * np.sqrt(bars_per_year))
    else:
        sharpe = 0.0
    downside = rets[rets < 0]
    if len(downside) > 0 and downside.std(ddof=0) > 0:
        bars_per_year = 96 * 365
        sortino = float(rets.mean() / downside.std(ddof=0) * np.sqrt(bars_per_year))
    else:
        sortino = 0.0

    rolling_max = np.maximum.accumulate(eq)
    dd = (eq - rolling_max) / np.maximum(rolling_max, 1e-12)
    max_dd = float(dd.min())

    return {
        "n_trades": int(len(trades)),
        "hit_rate": hit_rate,
        "avg_r": avg_r,
        "expectancy_r": expectancy,
        "profit_factor": pf,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown_pct": max_dd,
        "final_equity": float(eq[-1]),
        "total_return_pct": float((eq[-1] - initial) / initial),
    }
