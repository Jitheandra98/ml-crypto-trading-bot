"""Triple-barrier labeling with structure-based TP and SL.

For each candidate entry bar (where regime + setup align), we:
  1. Compute structure-based TP and SL (with ATR buffer)
  2. Walk forward up to `time_barrier_bars` bars
  3. Label: 1 (TP hit), 0 (SL hit), 2 (timeout / neither)

Conservative tie-break: if both TP and SL appear hit on the same bar, we
assume SL hit first. This biases the model pessimistically — a feature.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from trading_bot.bar import Bar
from trading_bot.core.features import atr_series
from trading_bot.core.setups import SetupSnapshot
from trading_bot.core.structure import Regime, StructureState


@dataclass(slots=True)
class LabeledSample:
    bar_idx: int
    direction: str   # "LONG" | "SHORT"
    entry_price: float
    tp_price: float
    sl_price: float
    proposed_rr: float
    label: int       # 0=SL, 1=TP, 2=timeout
    resolved_at_offset: int   # bars from entry to resolution; -1 if timeout


def is_long_candidate(state: StructureState, setup: SetupSnapshot) -> bool:
    if state.regime != Regime.BULL:
        return False
    return (
        setup.inside_bullish_fvg
        or setup.inside_bullish_ob
        or (setup.had_bullish_sweep_recent and setup.last_sweep_reversed)
    )


def is_short_candidate(state: StructureState, setup: SetupSnapshot) -> bool:
    if state.regime != Regime.BEAR:
        return False
    return (
        setup.inside_bearish_fvg
        or setup.inside_bearish_ob
        or (setup.had_bearish_sweep_recent and setup.last_sweep_reversed)
    )


def label_samples(
    bars: Sequence[Bar],
    states: Sequence[StructureState],
    setups: Sequence[SetupSnapshot],
    time_barrier_bars: int = 32,
    sl_buffer_atr: float = 0.10,
    tp_buffer_atr: float = 0.10,
    atr_period: int = 14,
    tie_break: str = "sl",
) -> list[LabeledSample]:
    """Generate labeled samples for every candidate entry bar."""
    if tie_break not in ("sl", "tp"):
        raise ValueError("tie_break must be 'sl' or 'tp'")
    n = len(bars)
    if not (len(states) == n == len(setups)):
        raise ValueError("bars, states, setups must all be same length")

    atr = atr_series(bars, period=atr_period)
    samples: list[LabeledSample] = []

    for t in range(n):
        s = states[t]
        ss = setups[t]
        bar = bars[t]
        a = atr[t] if atr[t] > 0 else 1e-9

        is_long = is_long_candidate(s, ss)
        is_short = is_short_candidate(s, ss)
        if not (is_long or is_short):
            continue
        if is_long and is_short:
            continue   # ambiguous, skip
        # Need both swing levels to define TP and SL
        if s.last_swing_high is None or s.last_swing_low is None:
            continue

        entry = bar.close
        if is_long:
            tp = s.last_swing_high.price + tp_buffer_atr * a
            sl = s.last_swing_low.price - sl_buffer_atr * a
            direction = "LONG"
            tp_dist = tp - entry
            sl_dist = entry - sl
        else:
            tp = s.last_swing_low.price - tp_buffer_atr * a
            sl = s.last_swing_high.price + sl_buffer_atr * a
            direction = "SHORT"
            tp_dist = entry - tp
            sl_dist = sl - entry

        # Sanity: skip degenerate cases where TP is on the wrong side
        if tp_dist <= 0 or sl_dist <= 0:
            continue
        rr = tp_dist / sl_dist

        # Forward walk
        label = 2
        resolved = -1
        end = min(n, t + 1 + time_barrier_bars)
        for j in range(t + 1, end):
            fb = bars[j]
            if is_long:
                tp_hit = fb.high >= tp
                sl_hit = fb.low <= sl
            else:
                tp_hit = fb.low <= tp
                sl_hit = fb.high >= sl

            if tp_hit and sl_hit:
                label = 0 if tie_break == "sl" else 1
                resolved = j - t
                break
            elif tp_hit:
                label = 1
                resolved = j - t
                break
            elif sl_hit:
                label = 0
                resolved = j - t
                break

        samples.append(
            LabeledSample(
                bar_idx=t,
                direction=direction,
                entry_price=entry,
                tp_price=tp,
                sl_price=sl,
                proposed_rr=rr,
                label=label,
                resolved_at_offset=resolved,
            )
        )
    return samples


def labels_to_dataframe(samples: Sequence[LabeledSample]) -> pd.DataFrame:
    if not samples:
        return pd.DataFrame(
            columns=["bar_idx", "direction", "entry_price", "tp_price", "sl_price",
                     "proposed_rr", "label", "resolved_at_offset"]
        )
    return pd.DataFrame([asdict(s) for s in samples])
