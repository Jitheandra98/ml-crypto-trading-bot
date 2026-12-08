"""Expected-value filter — converts model probabilities into trade decisions."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class TradeDecision:
    take_trade: bool
    direction: str   # "LONG" | "SHORT"
    expected_value: float
    p_tp: float
    p_sl: float
    p_timeout: float
    proposed_rr: float
    reason: str


def expected_value(
    p_tp: float, p_sl: float, p_timeout: float, rr: float, timeout_payoff: float = 0.0
) -> float:
    """EV in units of risk (1R).

    EV = P(TP) * R   - P(SL) * 1   + P(timeout) * timeout_payoff
    """
    return p_tp * rr - p_sl * 1.0 + p_timeout * timeout_payoff


def decide(
    direction: str,
    p_tp: float,
    p_sl: float,
    p_timeout: float,
    proposed_rr: float,
    ev_threshold: float = 0.20,
    min_p_tp: float = 0.45,
    timeout_payoff: float = 0.0,
) -> TradeDecision:
    """Apply EV filter + minimum-probability gate."""
    ev = expected_value(p_tp, p_sl, p_timeout, proposed_rr, timeout_payoff)
    if proposed_rr <= 0:
        return TradeDecision(False, direction, ev, p_tp, p_sl, p_timeout, proposed_rr,
                             "non-positive R:R")
    if p_tp < min_p_tp:
        return TradeDecision(False, direction, ev, p_tp, p_sl, p_timeout, proposed_rr,
                             f"P(TP)={p_tp:.2f} < min {min_p_tp}")
    if ev < ev_threshold:
        return TradeDecision(False, direction, ev, p_tp, p_sl, p_timeout, proposed_rr,
                             f"EV={ev:.2f} < threshold {ev_threshold}")
    return TradeDecision(True, direction, ev, p_tp, p_sl, p_timeout, proposed_rr, "ok")
