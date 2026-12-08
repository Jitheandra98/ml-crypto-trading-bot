"""Feature sanity checks."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_bot.bar import synthetic_bars
from trading_bot.core.features import (
    FEATURE_COLUMNS_NUMERIC,
    atr_series,
    compute_features,
)
from trading_bot.core.setups import (
    build_setup_snapshots,
    detect_fvgs,
    detect_liquidity_sweeps,
    detect_order_blocks,
)
from trading_bot.core.structure import StructureDetector


def test_atr_positive():
    bars = synthetic_bars(n=200, seed=4)
    atr = atr_series(bars, period=14)
    assert (atr > 0).all()


def test_features_have_no_nans_past_bootstrap():
    bars = synthetic_bars(n=400, seed=5)
    det = StructureDetector(3, 3, "body")
    states = det.compute_all(bars)
    fvgs = detect_fvgs(bars)
    obs = detect_order_blocks(bars, states)
    sweeps = detect_liquidity_sweeps(bars, states)
    snaps = build_setup_snapshots(bars, fvgs, obs, sweeps)
    df = compute_features(bars, states, snaps)
    # Past bar 250 (well past bootstrap), no NaNs in numeric features
    tail = df.iloc[250:][FEATURE_COLUMNS_NUMERIC]
    assert not tail.isna().any().any(), tail.columns[tail.isna().any()].tolist()


def test_one_hot_regime_sums_to_one():
    bars = synthetic_bars(n=300, seed=6)
    det = StructureDetector(3, 3, "body")
    states = det.compute_all(bars)
    fvgs = detect_fvgs(bars)
    obs = detect_order_blocks(bars, states)
    sweeps = detect_liquidity_sweeps(bars, states)
    snaps = build_setup_snapshots(bars, fvgs, obs, sweeps)
    df = compute_features(bars, states, snaps)
    onehot_sum = df["regime_bull"] + df["regime_bear"] + df["regime_range"]
    assert (onehot_sum == 1).all()


def test_atr_pct_of_price_in_reasonable_range():
    bars = synthetic_bars(n=300, seed=8)
    det = StructureDetector(3, 3, "body")
    states = det.compute_all(bars)
    fvgs = detect_fvgs(bars)
    obs = detect_order_blocks(bars, states)
    sweeps = detect_liquidity_sweeps(bars, states)
    snaps = build_setup_snapshots(bars, fvgs, obs, sweeps)
    df = compute_features(bars, states, snaps)
    # ATR% should never be absurd. Synthetic with vol=0.005 should be < 0.05
    assert df["atr_pct_of_price"].iloc[100:].max() < 0.10
    assert df["atr_pct_of_price"].iloc[100:].min() > 0


def test_feature_columns_present():
    bars = synthetic_bars(n=200, seed=9)
    det = StructureDetector(3, 3, "body")
    states = det.compute_all(bars)
    fvgs = detect_fvgs(bars)
    obs = detect_order_blocks(bars, states)
    sweeps = detect_liquidity_sweeps(bars, states)
    snaps = build_setup_snapshots(bars, fvgs, obs, sweeps)
    df = compute_features(bars, states, snaps)
    for col in FEATURE_COLUMNS_NUMERIC:
        assert col in df.columns, f"missing feature: {col}"
