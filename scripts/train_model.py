"""CLI: load bars → run pipeline → train model → save artifacts.

Usage:
    python scripts/train_model.py --bars data_store/btc_15m.parquet \\
        --config configs/default.yaml --model-dir model_artifacts/btc_15m_v1
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from trading_bot.bar import dataframe_to_bars
from trading_bot.core.features import FEATURE_COLUMNS_NUMERIC, compute_features
from trading_bot.core.setups import (
    build_setup_snapshots,
    detect_fvgs,
    detect_liquidity_sweeps,
    detect_order_blocks,
)
from trading_bot.core.structure import StructureDetector
from trading_bot.labeling.triple_barrier import label_samples, labels_to_dataframe
from trading_bot.model.train import save_model, train_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--bars", required=True, help="parquet/csv with OHLCV bars")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--registry", default=None, help="also register the model here and try to promote it")
    p.add_argument("--mlflow", action="store_true", help="log params, fold metrics and artifacts to MLflow")
    args = p.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text())
    bars_path = Path(args.bars)
    log.info("Loading bars from %s", bars_path)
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

    log.info("Running structure detector...")
    det = StructureDetector(
        swing_left=cfg["structure"]["swing_left"],
        swing_right=cfg["structure"]["swing_right"],
        break_rule=cfg["structure"]["break_rule"],
    )
    states = det.compute_all(bars)

    log.info("Detecting setups...")
    fvgs = detect_fvgs(bars)
    obs = detect_order_blocks(bars, states)
    sweeps = detect_liquidity_sweeps(bars, states)
    snaps = build_setup_snapshots(bars, fvgs, obs, sweeps)
    log.info("FVGs=%d  OBs=%d  Sweeps=%d", len(fvgs), len(obs), len(sweeps))

    log.info("Computing features...")
    feats = compute_features(
        bars, states, snaps,
        atr_period=cfg["features"]["atr_period"],
        bbw_period=cfg["features"]["bbw_period"],
        rv_periods=tuple(cfg["features"]["realized_vol_periods"]),
        htf_intervals_minutes=tuple(cfg["features"]["htf_intervals"]),
        bar_minutes=cfg["instrument"]["bar_minutes"],
    )

    log.info("Generating labels...")
    samples = label_samples(
        bars, states, snaps,
        time_barrier_bars=cfg["labeling"]["time_barrier_bars"],
        sl_buffer_atr=cfg["labeling"]["sl_buffer_atr"],
        tp_buffer_atr=cfg["labeling"]["tp_buffer_atr"],
        atr_period=cfg["features"]["atr_period"],
        tie_break=cfg["labeling"]["tie_break"],
    )
    if not samples:
        log.error("No labeled samples generated. Insufficient bars or no setups firing.")
        return 1
    label_df = labels_to_dataframe(samples)
    log.info("Generated %d labeled samples", len(label_df))
    log.info("Class distribution: SL=%d TP=%d TIMEOUT=%d",
             (label_df.label == 0).sum(),
             (label_df.label == 1).sum(),
             (label_df.label == 2).sum())

    # Build training matrix: features at the entry bar of each sample
    log.info("Aligning features to samples...")
    bar_idx = label_df["bar_idx"].values
    X = feats.iloc[bar_idx][FEATURE_COLUMNS_NUMERIC].copy()
    y = label_df["label"].values.astype(int)
    valid = ~X.isna().any(axis=1)
    X = X[valid]
    y = y[valid.values]
    bar_idx = bar_idx[valid.values]
    log.info("Final training set: %d rows × %d features", len(X), X.shape[1])

    if len(X) < 100:
        log.error("Too few samples (%d) for meaningful training.", len(X))
        return 1

    log.info("Training (walk-forward CV with embargo)...")
    result = train_model(X, y, sample_bar_indices=np.array(bar_idx),
                         config=cfg["model"]["cv"] | {
                             "params": cfg["model"]["params"],
                             "num_boost_round": cfg["model"]["num_boost_round"],
                             "early_stopping_rounds": cfg["model"]["early_stopping_rounds"],
                         })
    for fr in result.folds:
        log.info("Fold %d: logloss=%.4f acc=%.3f brier_tp=%.4f (n_train=%d n_val=%d)",
                 fr.fold, fr.val_logloss, fr.val_accuracy, fr.val_p_tp_brier,
                 fr.train_size, fr.val_size)

    save_model(result, args.model_dir)
    log.info("Saved model artifacts to %s", args.model_dir)
    if args.mlflow:
        from trading_bot.mlops.tracking import log_run

        log.info("MLflow run %s", log_run(result, cfg, args.model_dir))
    if args.registry:
        from trading_bot.mlops.registry import Registry

        reg = Registry(args.registry)
        v = reg.register(result, cfg, tags={"bars": str(bars_path)})
        ok, why = reg.promote(v)
        log.info("Registered v%d; promoted=%s (%s)", v, ok, why)
    return 0


if __name__ == "__main__":
    sys.exit(main())
