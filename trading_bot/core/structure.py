"""Structure detector — swing points + BOS/CHoCH state machine.

This is the foundation of the entire system. Every downstream component depends
on it being CORRECT and LEAKAGE-FREE.

Key invariants:
  * A swing at bar t is only CONFIRMED at bar t + swing_right.
  * At bar t, the state may only reference swings confirmed by bar t.
  * The output for bar t never depends on bars > t.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

from trading_bot.bar import Bar


class Regime(str, Enum):
    BULL = "BULL"
    BEAR = "BEAR"
    RANGE = "RANGE"


class EventType(str, Enum):
    BOS = "BOS"      # break of structure (continuation)
    CHOCH = "CHOCH"  # change of character (reversal)


@dataclass(frozen=True, slots=True)
class SwingPoint:
    """A confirmed pivot."""
    bar_idx: int          # bar at which the pivot price occurred
    confirmed_at: int     # bar at which it became confirmed (= bar_idx + swing_right)
    price: float
    is_high: bool         # True for swing high, False for swing low


@dataclass(frozen=True, slots=True)
class StructureEvent:
    """A break-of-structure or change-of-character event."""
    bar_idx: int
    event_type: EventType
    direction: Regime     # the regime AFTER the event
    broken_swing: SwingPoint
    break_price: float


@dataclass(slots=True)
class StructureState:
    """Snapshot of structure state at a single bar.

    This is what gets handed to the feature engineer. All fields reflect ONLY
    information available at bar `bar_idx`.
    """
    bar_idx: int
    regime: Regime
    last_swing_high: SwingPoint | None
    last_swing_low: SwingPoint | None
    last_event: StructureEvent | None
    bars_since_last_event: int   # 0 if event happened on this bar; large int if no event yet
    consecutive_hh: int = 0
    consecutive_hl: int = 0
    consecutive_lh: int = 0
    consecutive_ll: int = 0
    confirmed_swings: list[SwingPoint] = field(default_factory=list)


class StructureDetector:
    """Streaming structure detector with strict no-lookahead semantics.

    Usage (offline / batch):
        detector = StructureDetector(swing_left=3, swing_right=3, break_rule="body")
        states = detector.compute_all(bars)   # one state per bar

    Usage (live / streaming):
        detector = StructureDetector(...)
        for bar in incoming_bars:
            state = detector.update(bar)
    """

    def __init__(
        self,
        swing_left: int = 3,
        swing_right: int = 3,
        break_rule: str = "body",
    ):
        if swing_left < 1 or swing_right < 1:
            raise ValueError("swing_left and swing_right must be >= 1")
        if break_rule not in ("wick", "body", "close"):
            raise ValueError("break_rule must be 'wick', 'body', or 'close'")
        self.swing_left = swing_left
        self.swing_right = swing_right
        self.break_rule = break_rule

        # Streaming state
        self._bars: list[Bar] = []
        self._confirmed_swings: list[SwingPoint] = []
        self._regime: Regime = Regime.RANGE
        self._last_event: StructureEvent | None = None
        self._last_high: SwingPoint | None = None
        self._last_low: SwingPoint | None = None
        # counts of consecutive higher/lower swings (trend strength proxy)
        self._cons_hh = 0
        self._cons_hl = 0
        self._cons_lh = 0
        self._cons_ll = 0

    # --------------------------- public API ---------------------------

    def compute_all(self, bars: Sequence[Bar]) -> list[StructureState]:
        """Process a complete sequence of bars; return one state per bar."""
        # Reset
        self._bars = []
        self._confirmed_swings = []
        self._regime = Regime.RANGE
        self._last_event = None
        self._last_high = None
        self._last_low = None
        self._cons_hh = self._cons_hl = self._cons_lh = self._cons_ll = 0

        states: list[StructureState] = []
        for bar in bars:
            states.append(self.update(bar))
        return states

    def update(self, bar: Bar) -> StructureState:
        """Incremental update: append one bar, return state at this bar.

        All state changes from this method use ONLY data available at this bar
        (i.e. self._bars[: current_idx + 1]).
        """
        self._bars.append(bar)
        cur_idx = len(self._bars) - 1

        # 1. Confirm any swing that just satisfied the right-window.
        #    A swing centered at index k is confirmable when cur_idx >= k + swing_right.
        check_idx = cur_idx - self.swing_right
        if check_idx >= self.swing_left:
            self._maybe_confirm_swing_at(check_idx)

        # 2. Check for BOS / CHoCH on this bar's price action.
        self._check_break_at(cur_idx)

        # 3. Build immutable snapshot.
        if self._last_event is not None:
            bars_since = cur_idx - self._last_event.bar_idx
        else:
            bars_since = cur_idx + 1   # "never happened" — use bar count as proxy

        return StructureState(
            bar_idx=cur_idx,
            regime=self._regime,
            last_swing_high=self._last_high,
            last_swing_low=self._last_low,
            last_event=self._last_event,
            bars_since_last_event=bars_since,
            consecutive_hh=self._cons_hh,
            consecutive_hl=self._cons_hl,
            consecutive_lh=self._cons_lh,
            consecutive_ll=self._cons_ll,
            confirmed_swings=list(self._confirmed_swings),
        )

    # --------------------------- internals ---------------------------

    def _maybe_confirm_swing_at(self, k: int) -> None:
        """Check if bar k is a swing high or low (using bars [k-L, k+R])."""
        L, R = self.swing_left, self.swing_right
        if k - L < 0 or k + R >= len(self._bars):
            return
        center = self._bars[k]
        left_window = self._bars[k - L : k]
        right_window = self._bars[k + 1 : k + R + 1]

        # Strict inequality on both sides (avoids labelling flat consolidations).
        is_high = (
            all(center.high > b.high for b in left_window)
            and all(center.high > b.high for b in right_window)
        )
        is_low = (
            all(center.low < b.low for b in left_window)
            and all(center.low < b.low for b in right_window)
        )

        # A bar can technically be both (single-bar spike); prefer high if so —
        # arbitrary tie-break, very rare in practice.
        if is_high:
            sp = SwingPoint(
                bar_idx=k, confirmed_at=k + R, price=center.high, is_high=True
            )
            self._add_confirmed_swing(sp)
        elif is_low:
            sp = SwingPoint(
                bar_idx=k, confirmed_at=k + R, price=center.low, is_high=False
            )
            self._add_confirmed_swing(sp)

    def _add_confirmed_swing(self, sp: SwingPoint) -> None:
        """Update the most-recent-swing pointers and HH/HL/LH/LL counters."""
        self._confirmed_swings.append(sp)
        if sp.is_high:
            if self._last_high is not None:
                if sp.price > self._last_high.price:
                    self._cons_hh += 1
                    self._cons_lh = 0
                else:
                    self._cons_lh += 1
                    self._cons_hh = 0
            self._last_high = sp
        else:
            if self._last_low is not None:
                if sp.price > self._last_low.price:
                    self._cons_hl += 1
                    self._cons_ll = 0
                else:
                    self._cons_ll += 1
                    self._cons_hl = 0
            self._last_low = sp

    def _check_break_at(self, cur_idx: int) -> None:
        """Check whether the current bar breaks a confirmed swing."""
        bar = self._bars[cur_idx]

        # The price level that must be exceeded depends on break_rule.
        # body: max(open, close) on the up side, min(open, close) on the down side
        # close: just the close
        # wick: high (up) / low (down)
        if self.break_rule == "wick":
            up_test = bar.high
            down_test = bar.low
        elif self.break_rule == "close":
            up_test = bar.close
            down_test = bar.close
        else:  # body
            up_test = max(bar.open, bar.close)
            down_test = min(bar.open, bar.close)

        # Up-side break (above last confirmed swing high)
        if self._last_high is not None and up_test > self._last_high.price:
            new_regime = Regime.BULL
            event_type = EventType.BOS if self._regime == Regime.BULL else EventType.CHOCH
            # Special case: if regime was RANGE, it's BOS into trend, not a CHoCH
            if self._regime == Regime.RANGE:
                event_type = EventType.BOS
            self._last_event = StructureEvent(
                bar_idx=cur_idx,
                event_type=event_type,
                direction=new_regime,
                broken_swing=self._last_high,
                break_price=self._last_high.price,
            )
            self._regime = new_regime
            return  # at most one event per bar

        # Down-side break (below last confirmed swing low)
        if self._last_low is not None and down_test < self._last_low.price:
            new_regime = Regime.BEAR
            event_type = EventType.BOS if self._regime == Regime.BEAR else EventType.CHOCH
            if self._regime == Regime.RANGE:
                event_type = EventType.BOS
            self._last_event = StructureEvent(
                bar_idx=cur_idx,
                event_type=event_type,
                direction=new_regime,
                broken_swing=self._last_low,
                break_price=self._last_low.price,
            )
            self._regime = new_regime
