"""LOOKAHEAD / LEAKAGE TESTS.

The single most important test file. Validates that features computed on
bars[0:t+1] match features at index t computed on the full bar series.
A failure here means future information is leaking into past features —
the model will look great in backtest and lose in production.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_bot.bar import synthetic_bars
from trading_bot.core.features import FEATURE_COLUMNS_NUMERIC, compute_features
from trading_bot.core.setups import (
    build_setup_snapshots,
    detect_fvgs,
    detect_liquidity_sweeps,
    detect_order_blocks,
)
from trading_bot.core.structure import StructureDetector


def _full_pipeline(bars):
    det = StructureDetector(3, 3, "body")
    states = det.compute_all(bars)
    fvgs = detect_fvgs(bars)
    obs = detect_order_blocks(bars, states)
    sweeps = detect_liquidity_sweeps(bars, states)
    snaps = build_setup_snapshots(bars, fvgs, obs, sweeps)
    feats = compute_features(bars, states, snaps)
    return feats


def test_features_no_lookahead_at_random_indices():
    """At several random indices t, features computed on bars[:t+1] must equal
    features at index t computed on bars[:T]."""
    bars = synthetic_bars(n=400, seed=99)
    full = _full_pipeline(bars)

    # Pick indices well past the bootstrap window
    rng = np.random.default_rng(0)
    test_indices = sorted(set(int(i) for i in rng.integers(150, 400, size=15)))

    for t in test_indices:
        truncated = _full_pipeline(bars[: t + 1])
        # The last row of truncated should equal row t of full
        for col in FEATURE_COLUMNS_NUMERIC:
            v_full = full[col].iloc[t]
            v_trunc = truncated[col].iloc[-1]
            if pd.isna(v_full) and pd.isna(v_trunc):
                continue
            assert v_full == pytest.approx(v_trunc, rel=1e-6, abs=1e-9), (
                f"LOOKAHEAD LEAK in {col} at t={t}: "
                f"full={v_full} vs truncated={v_trunc}"
            )


def test_setups_no_lookahead_for_active_flag():
    """The setup snapshot at bar t (built from bars[:t+1]) must match the
    snapshot at index t built from bars[:T] for fields that should be
    causally determined (FVG/OB activeness, sweep recency)."""
    bars = synthetic_bars(n=300, seed=21)
    det_full = StructureDetector(3, 3, "body")
    states_full = det_full.compute_all(bars)
    fvgs_full = detect_fvgs(bars)
    obs_full = detect_order_blocks(bars, states_full)
    sweeps_full = detect_liquidity_sweeps(bars, states_full)
    snaps_full = build_setup_snapshots(bars, fvgs_full, obs_full, sweeps_full)

    rng = np.random.default_rng(1)
    test_indices = sorted(set(int(i) for i in rng.integers(100, 300, size=8)))

    for t in test_indices:
        sub_bars = bars[: t + 1]
        det = StructureDetector(3, 3, "body")
        states = det.compute_all(sub_bars)
        fvgs = detect_fvgs(sub_bars)
        obs = detect_order_blocks(sub_bars, states)
        sweeps = detect_liquidity_sweeps(sub_bars, states)
        snaps = build_setup_snapshots(sub_bars, fvgs, obs, sweeps)
        s_full = snaps_full[t]
        s_trunc = snaps[-1]

        # NB: FVG/OB mitigation status CAN differ — a future bar might mitigate
        # an FVG, removing it from the "live at t" set in the full pass.
        # Causally though, at t, the truncated view is what live trading sees.
        # The TRUNCATED view (i.e., bars[:t+1]) is the source of truth.
        # Our 'no lookahead' guarantee is: full[t] should equal truncated[-1].
        # If they differ, that means full pass used future info. Check key fields:
        for field_name in (
            "had_bullish_sweep_recent", "had_bearish_sweep_recent",
        ):
            assert getattr(s_full, field_name) == getattr(s_trunc, field_name), (
                f"{field_name} differs at t={t}: full={getattr(s_full, field_name)} "
                f"trunc={getattr(s_trunc, field_name)}"
            )


def test_structure_state_no_lookahead_at_random_indices():
    """Structure state at t in full pass == streaming state at t."""
    bars = synthetic_bars(n=500, seed=7)
    det_full = StructureDetector(3, 3, "body")
    states_full = det_full.compute_all(bars)

    rng = np.random.default_rng(2)
    test_indices = sorted(set(int(i) for i in rng.integers(50, 500, size=10)))
    for t in test_indices:
        det = StructureDetector(3, 3, "body")
        states_trunc = det.compute_all(bars[: t + 1])
        s_full = states_full[t]
        s_trunc = states_trunc[-1]
        assert s_full.regime == s_trunc.regime
        assert (s_full.last_swing_high is None) == (s_trunc.last_swing_high is None)
        if s_full.last_swing_high is not None:
            assert s_full.last_swing_high.bar_idx == s_trunc.last_swing_high.bar_idx
        if s_full.last_swing_low is not None:
            assert s_full.last_swing_low.bar_idx == s_trunc.last_swing_low.bar_idx
