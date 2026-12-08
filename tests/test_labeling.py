"""Triple-barrier labeling tests."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from trading_bot.bar import Bar, synthetic_bars
from trading_bot.core.setups import (
    build_setup_snapshots,
    detect_fvgs,
    detect_liquidity_sweeps,
    detect_order_blocks,
)
from trading_bot.core.structure import StructureDetector
from trading_bot.labeling.triple_barrier import label_samples


def test_label_pipeline_runs_on_medium_data(medium_bars):
    det = StructureDetector(3, 3, "body")
    states = det.compute_all(medium_bars)
    fvgs = detect_fvgs(medium_bars)
    obs = detect_order_blocks(medium_bars, states)
    sweeps = detect_liquidity_sweeps(medium_bars, states)
    snaps = build_setup_snapshots(medium_bars, fvgs, obs, sweeps)
    samples = label_samples(medium_bars, states, snaps)

    # All labels in valid set
    for s in samples:
        assert s.label in (0, 1, 2)
    # All have positive R:R
    for s in samples:
        assert s.proposed_rr > 0
    # Direction is LONG or SHORT
    for s in samples:
        assert s.direction in ("LONG", "SHORT")


def test_labels_resolve_at_correct_offset():
    """Synthetic large dataset: most non-timeout labels should resolve well
    inside the time barrier."""
    bars = synthetic_bars(n=2000, seed=33)
    det = StructureDetector(3, 3, "body")
    states = det.compute_all(bars)
    fvgs = detect_fvgs(bars)
    obs = detect_order_blocks(bars, states)
    sweeps = detect_liquidity_sweeps(bars, states)
    snaps = build_setup_snapshots(bars, fvgs, obs, sweeps)
    samples = label_samples(bars, states, snaps, time_barrier_bars=32)
    if not samples:
        pytest.skip("no candidate samples generated on this synthetic data")
    for s in samples:
        if s.label != 2:
            assert 1 <= s.resolved_at_offset <= 32
        else:
            assert s.resolved_at_offset == -1
