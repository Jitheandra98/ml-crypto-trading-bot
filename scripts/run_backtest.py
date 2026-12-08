"""CLI: backtest a trained model on a bar dataset.

Usage:
    python scripts/run_backtest.py --bars data_store/btc_15m.parquet \\
        --config configs/default.yaml --model-dir model_artifacts/btc_15m_v1 \\
        --equity-out backtest_equity.csv
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

from trading_bot.backtest.engine import run_backtest
from trading_bot.bar import dataframe_to_bars
from trading_bot.core.features import compute_features
from trading_bot.core.setups import (
    build_setup_snapshots,
    detect_fvgs,
    detect_liquidity_sweeps,
    detect_order_blocks,
)
from trading_bot.core.structure import StructureDetector
from trading_bot.model.predict import Predictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--bars", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--equity-out", default=None, help="optional CSV for equity curve")
    p.add_argument("--trades-out", default=None, help="optional CSV for trade log")
    args = p.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text())

    bars_path = Path(args.bars)
    if bars_path.suffix == ".parquet":
        df = pd.read_parquet(bars_path)
    else:
        df = pd.read_csv(bars_path, parse_dates=["timestamp"])
    if "timestamp" in df.columns:
        df = df.set_index("timestamp")
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    bars = dataframe_to_bars(df)
    log.info("Loaded %d bars", len(bars))

    det = StructureDetector(
        swing_left=cfg["structure"]["swing_left"],
        swing_right=cfg["structure"]["swing_right"],
        break_rule=cfg["structure"]["break_rule"],
    )
    states = det.compute_all(bars)
    fvgs = detect_fvgs(bars)
    obs = detect_order_blocks(bars, states)
    sweeps = detect_liquidity_sweeps(bars, states)
    snaps = build_setup_snapshots(bars, fvgs, obs, sweeps)
    feats = compute_features(
        bars, states, snaps,
        atr_period=cfg["features"]["atr_period"],
        bbw_period=cfg["features"]["bbw_period"],
        rv_periods=tuple(cfg["features"]["realized_vol_periods"]),
        htf_intervals_minutes=tuple(cfg["features"]["htf_intervals"]),
        bar_minutes=cfg["instrument"]["bar_minutes"],
    )

    log.info("Loading model...")
    pred = Predictor(args.model_dir)

    def predict_fn(X: pd.DataFrame):
        return pred.predict(X)

    log.info("Running backtest...")
    result = run_backtest(bars, states, snaps, feats, predict_fn, cfg)

    print("\n========== Backtest Metrics ==========")
    for k, v in result.metrics.items():
        if isinstance(v, float):
            print(f"  {k:25s} {v:>10.4f}")
        else:
            print(f"  {k:25s} {v:>10}")
    print("======================================\n")

    if args.equity_out:
        result.equity_curve.to_csv(args.equity_out, header=True)
        log.info("Wrote equity curve to %s", args.equity_out)
    if args.trades_out:
        rows = []
        for t in result.trades:
            rows.append({
                "entry_bar": t.entry_bar, "exit_bar": t.exit_bar,
                "direction": t.direction, "entry": t.entry_price,
                "tp": t.tp_price, "sl": t.sl_price, "exit": t.exit_price,
                "qty": t.qty, "pnl": t.pnl, "r_multiple": t.r_multiple,
                "exit_reason": t.exit_reason,
                "p_tp": t.decision.p_tp, "ev": t.decision.expected_value,
            })
        pd.DataFrame(rows).to_csv(args.trades_out, index=False)
        log.info("Wrote trade log to %s", args.trades_out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
