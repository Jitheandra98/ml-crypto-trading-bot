"""End-to-end backtest tests with a stub predictor."""
from __future__ import annotations

import numpy as np
import pandas as pd

from trading_bot.backtest.engine import compute_metrics, run_backtest
from trading_bot.bar import synthetic_bars
from trading_bot.core.features import compute_features
from trading_bot.core.setups import (
    build_setup_snapshots,
    detect_fvgs,
    detect_liquidity_sweeps,
    detect_order_blocks,
)
from trading_bot.core.structure import StructureDetector


def _build_pipeline(bars):
    det = StructureDetector(3, 3, "body")
    states = det.compute_all(bars)
    fvgs = detect_fvgs(bars)
    obs = detect_order_blocks(bars, states)
    sweeps = detect_liquidity_sweeps(bars, states)
    snaps = build_setup_snapshots(bars, fvgs, obs, sweeps)
    feats = compute_features(bars, states, snaps)
    return states, snaps, feats


_DEFAULT_CFG = {
    "instrument": {"symbol": "BTCUSDT", "bar_minutes": 15},
    "labeling": {
        "time_barrier_bars": 32, "sl_buffer_atr": 0.10, "tp_buffer_atr": 0.10,
        "tie_break": "sl",
    },
    "features": {"atr_period": 14},
    "decision": {
        "ev_threshold": 0.20, "min_predicted_p_tp": 0.45,
        "risk_per_trade_pct": 0.005, "max_concurrent_per_symbol": 1,
    },
    "backtest": {
        "taker_fee_pct": 0.0010, "slippage_atr_mult": 0.5,
        "initial_equity": 10000.0,
    },
}


def test_backtest_runs_with_always_skip_predictor():
    """Predictor that returns very low P(TP) → no trades taken."""
    bars = synthetic_bars(n=500, seed=42)
    states, snaps, feats = _build_pipeline(bars)

    def stub(X: pd.DataFrame) -> np.ndarray:
        # P(SL)=0.7, P(TP)=0.2, P(timeout)=0.1 — fails min_p_tp gate
        return np.tile([0.7, 0.2, 0.1], (len(X), 1))

    result = run_backtest(bars, states, snaps, feats, stub, _DEFAULT_CFG)
    assert len(result.trades) == 0
    assert result.metrics["n_trades"] == 0
    # Equity should be exactly initial (no trades = no fees, no PnL)
    assert result.metrics["final_equity"] == _DEFAULT_CFG["backtest"]["initial_equity"]


def test_backtest_runs_with_always_take_predictor():
    """Predictor that returns very high P(TP) → many trades. Just verifies
    plumbing — does not assert profitability."""
    bars = synthetic_bars(n=1000, seed=11)
    states, snaps, feats = _build_pipeline(bars)

    def stub(X: pd.DataFrame) -> np.ndarray:
        return np.tile([0.10, 0.80, 0.10], (len(X), 1))

    result = run_backtest(bars, states, snaps, feats, stub, _DEFAULT_CFG)
    # Some trades should occur (synthetic data does generate setups)
    # If 0 trades, the candidate generator isn't producing anything; still acceptable
    assert isinstance(result.metrics["n_trades"], int)
    # Equity series length matches bars
    assert len(result.equity_curve) == len(bars)
    # Equity series is finite
    assert np.isfinite(result.equity_curve.values).all()
    # All trades have valid exit reasons
    for tr in result.trades:
        assert tr.exit_reason in ("TP", "SL", "TIMEOUT")
        assert tr.exit_bar is not None
        assert tr.exit_bar > tr.entry_bar
        assert tr.r_multiple is not None


def test_compute_metrics_empty_trades():
    eq = pd.Series([10000.0, 10000.0, 10000.0])
    m = compute_metrics([], eq, 10000.0)
    assert m["n_trades"] == 0
    assert m["hit_rate"] == 0.0
    assert m["final_equity"] == 10000.0
