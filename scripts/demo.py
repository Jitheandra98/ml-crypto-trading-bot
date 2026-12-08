"""End-to-end smoke demo on synthetic data.

Generates synthetic BTC-like bars, runs the full pipeline (structure → setups →
features → labels → train → backtest), and prints metrics. Useful as a sanity
check that the system runs end-to-end without external dependencies.

Usage: python scripts/demo.py
"""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import numpy as np
import yaml

from trading_bot.backtest.engine import run_backtest
from trading_bot.bar import synthetic_bars
from trading_bot.core.features import FEATURE_COLUMNS_NUMERIC, compute_features
from trading_bot.core.setups import (
    build_setup_snapshots,
    detect_fvgs,
    detect_liquidity_sweeps,
    detect_order_blocks,
)
from trading_bot.core.structure import StructureDetector
from trading_bot.labeling.triple_barrier import label_samples, labels_to_dataframe
from trading_bot.model.predict import Predictor
from trading_bot.model.train import save_model, train_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def main() -> int:
    log.info("=== Step 1: Generate synthetic bars ===")
    bars = synthetic_bars(n=4000, seed=42, vol=0.008)
    log.info("Generated %d bars", len(bars))

    log.info("=== Step 2: Structure detector ===")
    det = StructureDetector(swing_left=3, swing_right=3, break_rule="body")
    states = det.compute_all(bars)

    log.info("=== Step 3: Setup detectors ===")
    fvgs = detect_fvgs(bars)
    obs = detect_order_blocks(bars, states)
    sweeps = detect_liquidity_sweeps(bars, states)
    snaps = build_setup_snapshots(bars, fvgs, obs, sweeps)
    log.info("FVGs=%d  OBs=%d  Sweeps=%d", len(fvgs), len(obs), len(sweeps))

    log.info("=== Step 4: Features ===")
    feats = compute_features(bars, states, snaps)
    log.info("Feature matrix: %s", feats.shape)

    log.info("=== Step 5: Labels ===")
    samples = label_samples(bars, states, snaps)
    label_df = labels_to_dataframe(samples)
    log.info("Labeled %d samples", len(label_df))
    if len(label_df) == 0:
        log.error("No labeled samples — abort demo.")
        return 1
    log.info("Class dist:  SL=%d  TP=%d  TIMEOUT=%d",
             (label_df.label == 0).sum(),
             (label_df.label == 1).sum(),
             (label_df.label == 2).sum())

    log.info("=== Step 6: Train ===")
    bar_idx = label_df["bar_idx"].values
    X = feats.iloc[bar_idx][FEATURE_COLUMNS_NUMERIC].copy()
    y = label_df["label"].values.astype(int)
    valid = ~X.isna().any(axis=1)
    X = X[valid]
    y = y[valid.values]
    bar_idx_clean = bar_idx[valid.values]
    log.info("Training set: %d × %d", *X.shape)

    if len(X) < 80:
        log.warning("Very small training set — model will be poor. Continuing anyway.")

    cv_cfg = {
        "n_folds": min(4, max(2, len(X) // 50)),
        "embargo_bars": 32,
        "purge": True,
        "params": {
            "objective": "multiclass", "num_class": 3, "learning_rate": 0.05,
            "num_leaves": 31, "min_data_in_leaf": 10, "verbose": -1,
        },
        "num_boost_round": 100,
        "early_stopping_rounds": 30,
    }
    result = train_model(X, y, np.array(bar_idx_clean), cv_cfg)
    for fr in result.folds:
        log.info("Fold %d: logloss=%.4f acc=%.3f brier_tp=%.4f",
                 fr.fold, fr.val_logloss, fr.val_accuracy, fr.val_p_tp_brier)

    with tempfile.TemporaryDirectory() as td:
        log.info("=== Step 7: Save & reload model ===")
        save_model(result, td)
        pred = Predictor(td)

        log.info("=== Step 8: Backtest ===")
        cfg = {
            "instrument": {"symbol": "DEMO", "bar_minutes": 15},
            "labeling": {
                "time_barrier_bars": 32, "sl_buffer_atr": 0.10,
                "tp_buffer_atr": 0.10, "tie_break": "sl",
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
        bt = run_backtest(bars, states, snaps, feats, lambda X: pred.predict(X), cfg)

        log.info("=== Demo metrics ===")
        for k, v in bt.metrics.items():
            if isinstance(v, float):
                log.info("  %-25s %10.4f", k, v)
            else:
                log.info("  %-25s %10s", k, v)

    log.info("=== Demo complete — full pipeline OK ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
