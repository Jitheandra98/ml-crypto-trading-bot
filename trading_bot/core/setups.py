"""Setup detectors — Fair Value Gap, Order Block, Liquidity Sweep.

Each returns a per-bar annotation. All computations use only data up to and
including the current bar, with one explicit exception (FVG/OB confirmation
requires the third bar of the pattern, which IS available at the bar of
detection — the pattern is detected at bar t referencing bars t-2..t).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from trading_bot.bar import Bar
from trading_bot.core.structure import StructureState


# =============================== FVG ===============================

@dataclass(slots=True)
class FVG:
    """A Fair Value Gap formed at bar `formation_bar` (the 3rd bar of the pattern).

    For a bullish FVG: bar[formation_bar - 2].high < bar[formation_bar].low
    For a bearish FVG: bar[formation_bar - 2].low  > bar[formation_bar].high

    The "gap" is the price range between those two levels.
    """
    formation_bar: int
    is_bullish: bool
    upper: float
    lower: float
    mitigated_at: int | None = None  # bar index where price closed back through

    @property
    def mid(self) -> float:
        return (self.upper + self.lower) / 2.0

    @property
    def size(self) -> float:
        return self.upper - self.lower

    def is_alive(self, at_bar: int) -> bool:
        return self.mitigated_at is None or self.mitigated_at > at_bar

    def contains(self, price: float) -> bool:
        return self.lower <= price <= self.upper


def detect_fvgs(
    bars: Sequence[Bar], min_size_atr: float = 0.0, atrs: Sequence[float] | None = None
) -> list[FVG]:
    """Detect all FVGs across the bar history, with mitigation tracking.

    `min_size_atr` filters out micro-FVGs whose size is less than min_size_atr * ATR
    at the formation bar. Pass None for atrs to disable filtering.
    """
    fvgs: list[FVG] = []
    n = len(bars)
    for t in range(2, n):
        b0, b1, b2 = bars[t - 2], bars[t - 1], bars[t]
        # Bullish FVG: gap above b0.high, below b2.low
        if b0.high < b2.low:
            size = b2.low - b0.high
            if min_size_atr > 0 and atrs is not None and atrs[t] > 0:
                if size < min_size_atr * atrs[t]:
                    continue
            fvgs.append(FVG(formation_bar=t, is_bullish=True, upper=b2.low, lower=b0.high))
        # Bearish FVG: gap below b0.low, above b2.high
        elif b0.low > b2.high:
            size = b0.low - b2.high
            if min_size_atr > 0 and atrs is not None and atrs[t] > 0:
                if size < min_size_atr * atrs[t]:
                    continue
            fvgs.append(FVG(formation_bar=t, is_bullish=False, upper=b0.low, lower=b2.high))

    # Mitigation pass: a bullish FVG is mitigated when a subsequent bar closes
    # below its lower bound; bearish when a bar closes above its upper bound.
    for fvg in fvgs:
        for j in range(fvg.formation_bar + 1, n):
            if fvg.is_bullish and bars[j].close < fvg.lower:
                fvg.mitigated_at = j
                break
            if not fvg.is_bullish and bars[j].close > fvg.upper:
                fvg.mitigated_at = j
                break
    return fvgs


# =============================== Order Block ===============================

@dataclass(slots=True)
class OrderBlock:
    """An order block: the last opposite-direction candle before a displacement
    that broke a prior swing.

    Bullish OB: the last DOWN-close candle before a body-break above a swing high.
    Bearish OB: the last UP-close candle before a body-break below a swing low.
    """
    formation_bar: int       # the OB candle itself
    break_bar: int           # the bar that broke the swing (= activation)
    is_bullish: bool
    upper: float             # high of the OB candle (for bullish: top edge)
    lower: float             # low of the OB candle
    mitigated_at: int | None = None

    @property
    def mid(self) -> float:
        return (self.upper + self.lower) / 2.0

    @property
    def size(self) -> float:
        return self.upper - self.lower

    def is_alive(self, at_bar: int) -> bool:
        return self.mitigated_at is None or self.mitigated_at > at_bar

    def contains(self, price: float) -> bool:
        return self.lower <= price <= self.upper


def detect_order_blocks(
    bars: Sequence[Bar], states: Sequence[StructureState]
) -> list[OrderBlock]:
    """Detect OBs anchored to BOS events from the structure detector."""
    obs: list[OrderBlock] = []
    seen_event_bars: set[int] = set()
    for state in states:
        if state.last_event is None:
            continue
        ev = state.last_event
        if ev.bar_idx in seen_event_bars:
            continue
        seen_event_bars.add(ev.bar_idx)
        # We only care about events that established a directional regime
        if ev.direction not in ("BULL", "BEAR"):
            continue

        is_bullish = ev.direction == "BULL"
        # Look back from the break bar for the most recent opposite-direction candle.
        ob_idx: int | None = None
        for j in range(ev.bar_idx - 1, max(-1, ev.bar_idx - 20), -1):
            if j < 0:
                break
            b = bars[j]
            if is_bullish and b.close < b.open:    # last down candle before bullish break
                ob_idx = j
                break
            if not is_bullish and b.close > b.open:
                ob_idx = j
                break
        if ob_idx is None:
            continue
        b = bars[ob_idx]
        obs.append(
            OrderBlock(
                formation_bar=ob_idx,
                break_bar=ev.bar_idx,
                is_bullish=is_bullish,
                upper=b.high,
                lower=b.low,
            )
        )

    # Mitigation
    n = len(bars)
    for ob in obs:
        for j in range(ob.break_bar + 1, n):
            # bullish OB invalidated if a bar closes below the OB low
            if ob.is_bullish and bars[j].close < ob.lower:
                ob.mitigated_at = j
                break
            if not ob.is_bullish and bars[j].close > ob.upper:
                ob.mitigated_at = j
                break
    return obs


# =============================== Liquidity Sweep ===============================

@dataclass(slots=True)
class LiquiditySweep:
    """A bar that pierced a confirmed swing high/low with its wick but closed
    back through it, optionally followed by a reversal candle.
    """
    bar_idx: int
    is_bullish: bool          # True = swept SSL (sells stops below), bullish reversal expected
    swept_swing_price: float
    depth: float              # how far the wick exceeded the swing
    reversed_next_bar: bool


def detect_liquidity_sweeps(
    bars: Sequence[Bar],
    states: Sequence[StructureState],
    min_depth_atr: float = 0.0,
    atrs: Sequence[float] | None = None,
) -> list[LiquiditySweep]:
    """Detect bars that swept a swing then closed back."""
    sweeps: list[LiquiditySweep] = []
    n = len(bars)
    for t in range(1, n):
        bar = bars[t]
        state_prev = states[t - 1]   # only swings confirmed BEFORE this bar count

        # Bullish sweep: wick below last swing low, close above it
        if state_prev.last_swing_low is not None:
            sw = state_prev.last_swing_low
            if bar.low < sw.price and bar.close > sw.price:
                depth = sw.price - bar.low
                if min_depth_atr > 0 and atrs is not None and atrs[t] > 0:
                    if depth < min_depth_atr * atrs[t]:
                        pass  # don't append — too shallow
                    else:
                        rev = (t + 1 < n) and (bars[t + 1].close > bar.close)
                        sweeps.append(LiquiditySweep(t, True, sw.price, depth, rev))
                        continue
                else:
                    rev = (t + 1 < n) and (bars[t + 1].close > bar.close)
                    sweeps.append(LiquiditySweep(t, True, sw.price, depth, rev))
                    continue

        # Bearish sweep
        if state_prev.last_swing_high is not None:
            sw = state_prev.last_swing_high
            if bar.high > sw.price and bar.close < sw.price:
                depth = bar.high - sw.price
                if min_depth_atr > 0 and atrs is not None and atrs[t] > 0:
                    if depth < min_depth_atr * atrs[t]:
                        continue
                rev = (t + 1 < n) and (bars[t + 1].close < bar.close)
                sweeps.append(LiquiditySweep(t, False, sw.price, depth, rev))
    return sweeps


# =============================== Per-bar setup snapshot ===============================

@dataclass(slots=True)
class SetupSnapshot:
    """All setup-related info computable at bar t, ready for feature engineering."""
    bar_idx: int
    inside_bullish_fvg: bool
    inside_bearish_fvg: bool
    bullish_fvg_age: int       # 0 if no live FVG containing price
    bearish_fvg_age: int
    bullish_fvg_size: float
    bearish_fvg_size: float
    inside_bullish_ob: bool
    inside_bearish_ob: bool
    bullish_ob_age: int
    bearish_ob_age: int
    bullish_ob_size: float
    bearish_ob_size: float
    had_bullish_sweep_recent: bool   # within last 3 bars
    had_bearish_sweep_recent: bool
    last_sweep_depth: float
    last_sweep_reversed: bool


def build_setup_snapshots(
    bars: Sequence[Bar],
    fvgs: Sequence[FVG],
    obs: Sequence[OrderBlock],
    sweeps: Sequence[LiquiditySweep],
    sweep_lookback: int = 3,
) -> list[SetupSnapshot]:
    """Materialize a per-bar setup snapshot.

    For each bar t, determine whether price (close) is inside any LIVE FVG/OB,
    and whether a sweep happened in the recent lookback window.
    """
    snapshots: list[SetupSnapshot] = []

    # Index sweeps by bar for O(1) lookup
    sweeps_by_bar: dict[int, LiquiditySweep] = {s.bar_idx: s for s in sweeps}

    for t, bar in enumerate(bars):
        price = bar.close

        # Find most recent (newest) live containing FVG by direction
        cur_bull_fvg: FVG | None = None
        cur_bear_fvg: FVG | None = None
        for f in fvgs:
            if f.formation_bar > t:
                break
            if not f.is_alive(t):
                continue
            if not f.contains(price):
                continue
            if f.is_bullish and (cur_bull_fvg is None or f.formation_bar > cur_bull_fvg.formation_bar):
                cur_bull_fvg = f
            elif not f.is_bullish and (cur_bear_fvg is None or f.formation_bar > cur_bear_fvg.formation_bar):
                cur_bear_fvg = f

        # OBs
        cur_bull_ob: OrderBlock | None = None
        cur_bear_ob: OrderBlock | None = None
        for ob in obs:
            if ob.break_bar > t:
                break
            if not ob.is_alive(t):
                continue
            if not ob.contains(price):
                continue
            if ob.is_bullish and (cur_bull_ob is None or ob.formation_bar > cur_bull_ob.formation_bar):
                cur_bull_ob = ob
            elif not ob.is_bullish and (cur_bear_ob is None or ob.formation_bar > cur_bear_ob.formation_bar):
                cur_bear_ob = ob

        # Recent sweeps
        had_bull_sweep = had_bear_sweep = False
        last_depth = 0.0
        last_reversed = False
        for k in range(max(0, t - sweep_lookback + 1), t + 1):
            s = sweeps_by_bar.get(k)
            if s is None:
                continue
            if s.is_bullish:
                had_bull_sweep = True
            else:
                had_bear_sweep = True
            last_depth = s.depth
            last_reversed = s.reversed_next_bar

        snapshots.append(
            SetupSnapshot(
                bar_idx=t,
                inside_bullish_fvg=cur_bull_fvg is not None,
                inside_bearish_fvg=cur_bear_fvg is not None,
                bullish_fvg_age=(t - cur_bull_fvg.formation_bar) if cur_bull_fvg else 0,
                bearish_fvg_age=(t - cur_bear_fvg.formation_bar) if cur_bear_fvg else 0,
                bullish_fvg_size=cur_bull_fvg.size if cur_bull_fvg else 0.0,
                bearish_fvg_size=cur_bear_fvg.size if cur_bear_fvg else 0.0,
                inside_bullish_ob=cur_bull_ob is not None,
                inside_bearish_ob=cur_bear_ob is not None,
                bullish_ob_age=(t - cur_bull_ob.formation_bar) if cur_bull_ob else 0,
                bearish_ob_age=(t - cur_bear_ob.formation_bar) if cur_bear_ob else 0,
                bullish_ob_size=cur_bull_ob.size if cur_bull_ob else 0.0,
                bearish_ob_size=cur_bear_ob.size if cur_bear_ob else 0.0,
                had_bullish_sweep_recent=had_bull_sweep,
                had_bearish_sweep_recent=had_bear_sweep,
                last_sweep_depth=last_depth,
                last_sweep_reversed=last_reversed,
            )
        )
    return snapshots
