"""Feature engineering — ~40 features per bar, leakage-tested.

The contract: `compute_features(bars, structure_states, setup_snapshots)`
returns a DataFrame indexed by bar where each row uses ONLY data from that bar
and earlier. The `test_lookahead.py` suite enforces this with a slicing test.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd

from trading_bot.bar import Bar
from trading_bot.core.setups import SetupSnapshot
from trading_bot.core.structure import Regime, StructureState


# --------------------------- core indicators ---------------------------

def true_range(prev_close: float, high: float, low: float) -> float:
    return max(high - low, abs(high - prev_close), abs(low - prev_close))


def atr_series(bars: Sequence[Bar], period: int = 14) -> np.ndarray:
    """ATR via Wilder smoothing. Returns array of len(bars); index < period uses partial."""
    n = len(bars)
    out = np.zeros(n, dtype=float)
    if n == 0:
        return out
    trs = np.zeros(n, dtype=float)
    trs[0] = bars[0].high - bars[0].low
    for i in range(1, n):
        trs[i] = true_range(bars[i - 1].close, bars[i].high, bars[i].low)
    # Wilder smoothing
    if n <= period:
        # not enough bars — use simple average so far
        running = np.cumsum(trs) / np.arange(1, n + 1)
        return running
    out[:period] = trs[:period].mean()
    for i in range(period, n):
        out[i] = (out[i - 1] * (period - 1) + trs[i]) / period
    out[:period] = np.cumsum(trs[:period]) / np.arange(1, period + 1)
    return out


def realized_vol(closes: np.ndarray, window: int) -> np.ndarray:
    """Realized vol = stdev of log returns over a rolling window."""
    n = len(closes)
    out = np.zeros(n, dtype=float)
    if n < 2:
        return out
    log_r = np.zeros(n, dtype=float)
    log_r[1:] = np.diff(np.log(np.maximum(closes, 1e-12)))
    for i in range(1, n):
        start = max(1, i - window + 1)
        out[i] = log_r[start : i + 1].std(ddof=0)
    return out


def bollinger_bandwidth(closes: np.ndarray, period: int = 20) -> np.ndarray:
    """BBW = (upper - lower) / middle = (2 * 2*std) / mean."""
    n = len(closes)
    out = np.zeros(n, dtype=float)
    for i in range(n):
        start = max(0, i - period + 1)
        window = closes[start : i + 1]
        if len(window) < 2:
            continue
        m = window.mean()
        s = window.std(ddof=0)
        out[i] = (4 * s) / m if m > 0 else 0.0
    return out


def htf_regime_proxy(states: Sequence[StructureState], states_per_htf_bar: int) -> list[str]:
    """Approximate higher-TF regime by sampling base-TF state every N bars
    and forward-filling. Cheap proxy; a true HTF detector would reaggregate
    bars and run the structure detector on the aggregated series.
    """
    out: list[str] = []
    last_regime = "RANGE"
    for i, s in enumerate(states):
        if i % states_per_htf_bar == 0:
            last_regime = s.regime.value
        out.append(last_regime)
    return out


# --------------------------- feature assembly ---------------------------

def compute_features(
    bars: Sequence[Bar],
    states: Sequence[StructureState],
    setups: Sequence[SetupSnapshot],
    atr_period: int = 14,
    bbw_period: int = 20,
    rv_periods: tuple[int, ...] = (20, 96),
    htf_intervals_minutes: tuple[int, ...] = (60, 240),
    bar_minutes: int = 15,
) -> pd.DataFrame:
    """Build the per-bar feature matrix.

    Returns a DataFrame indexed by bar timestamp with one row per bar and
    a column per feature. Rows where features are not yet meaningful (early
    bootstrap window) will contain NaN — caller should drop them before
    training.
    """
    n = len(bars)
    if n == 0:
        return pd.DataFrame()
    if not (len(states) == n == len(setups)):
        raise ValueError("bars, states, setups must all be same length")

    closes = np.array([b.close for b in bars], dtype=float)
    highs = np.array([b.high for b in bars], dtype=float)
    lows = np.array([b.low for b in bars], dtype=float)
    opens = np.array([b.open for b in bars], dtype=float)
    volumes = np.array([b.volume for b in bars], dtype=float)
    timestamps = [b.timestamp for b in bars]

    atr = atr_series(bars, period=atr_period)
    bbw = bollinger_bandwidth(closes, period=bbw_period)
    rv = {p: realized_vol(closes, p) for p in rv_periods}

    htf_regimes: dict[int, list[str]] = {}
    for htf_min in htf_intervals_minutes:
        per = max(1, htf_min // bar_minutes)
        htf_regimes[htf_min] = htf_regime_proxy(states, per)

    rows: list[dict] = []
    for t in range(n):
        s = states[t]
        ss = setups[t]
        bar = bars[t]
        a = atr[t] if atr[t] > 0 else 1e-9   # avoid div-by-zero

        # returns over various lookbacks
        def ret(lb: int) -> float:
            j = t - lb
            if j < 0:
                return 0.0
            prev = closes[j]
            if prev <= 0:
                return 0.0
            return (closes[t] - prev) / prev

        # body & wick metrics over last 3 bars
        body3 = sum(abs(bars[k].close - bars[k].open) for k in range(max(0, t - 2), t + 1))
        rng3 = sum((bars[k].high - bars[k].low) for k in range(max(0, t - 2), t + 1))
        body_to_range_3 = body3 / rng3 if rng3 > 0 else 0.0

        # displacement: max |body| in last 5 / mean |body| in last 20
        body_window_20 = [
            abs(bars[k].close - bars[k].open) for k in range(max(0, t - 19), t + 1)
        ]
        max_body_5 = max(
            (abs(bars[k].close - bars[k].open) for k in range(max(0, t - 4), t + 1)),
            default=0.0,
        )
        mean_body_20 = sum(body_window_20) / len(body_window_20) if body_window_20 else 1e-9
        displacement_ratio = max_body_5 / mean_body_20 if mean_body_20 > 0 else 0.0

        # volume features
        vol_window = volumes[max(0, t - 19) : t + 1]
        vol_mean = vol_window.mean() if len(vol_window) > 0 else 0.0
        vol_std = vol_window.std(ddof=0) if len(vol_window) > 1 else 0.0
        vol_ratio = bar.volume / vol_mean if vol_mean > 0 else 0.0
        vol_z = (bar.volume - vol_mean) / vol_std if vol_std > 0 else 0.0

        # cyclic time features
        hour = bar.timestamp.hour
        dow = bar.timestamp.weekday()
        hour_sin = math.sin(2 * math.pi * hour / 24)
        hour_cos = math.cos(2 * math.pi * hour / 24)
        dow_sin = math.sin(2 * math.pi * dow / 7)
        dow_cos = math.cos(2 * math.pi * dow / 7)

        # structural distances (in ATR units)
        if s.last_swing_high is not None:
            dist_to_high_atr = (s.last_swing_high.price - bar.close) / a
            high_age = t - s.last_swing_high.bar_idx
        else:
            dist_to_high_atr = 0.0
            high_age = 0
        if s.last_swing_low is not None:
            dist_to_low_atr = (bar.close - s.last_swing_low.price) / a
            low_age = t - s.last_swing_low.bar_idx
        else:
            dist_to_low_atr = 0.0
            low_age = 0

        row = {
            "timestamp": bar.timestamp,
            "bar_idx": t,
            # raw price context
            "close": bar.close,
            "atr": a,
            "atr_pct_of_price": a / bar.close if bar.close > 0 else 0.0,
            # returns
            "ret_1": ret(1),
            "ret_4": ret(4),
            "ret_16": ret(16),
            # vol/vola
            "bbw": bbw[t],
            **{f"rv_{p}": rv[p][t] for p in rv_periods},
            "atr_change_4": (atr[t] - atr[max(0, t - 4)]) / atr[max(0, t - 4)] if atr[max(0, t - 4)] > 0 else 0.0,
            # candle anatomy
            "body_to_range_3": body_to_range_3,
            "displacement_ratio": displacement_ratio,
            # volume
            "vol_ratio_20": vol_ratio,
            "vol_zscore_20": vol_z,
            # time
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "dow_sin": dow_sin,
            "dow_cos": dow_cos,
            # regime (one-hot)
            "regime_bull": 1 if s.regime == Regime.BULL else 0,
            "regime_bear": 1 if s.regime == Regime.BEAR else 0,
            "regime_range": 1 if s.regime == Regime.RANGE else 0,
            "bars_since_last_event": min(s.bars_since_last_event, 1000),
            "consecutive_hh": s.consecutive_hh,
            "consecutive_hl": s.consecutive_hl,
            "consecutive_lh": s.consecutive_lh,
            "consecutive_ll": s.consecutive_ll,
            # structural distances
            "dist_to_swing_high_atr": dist_to_high_atr,
            "dist_to_swing_low_atr": dist_to_low_atr,
            "swing_high_age_bars": min(high_age, 1000),
            "swing_low_age_bars": min(low_age, 1000),
            # setups
            "inside_bullish_fvg": int(ss.inside_bullish_fvg),
            "inside_bearish_fvg": int(ss.inside_bearish_fvg),
            "bullish_fvg_age": ss.bullish_fvg_age,
            "bearish_fvg_age": ss.bearish_fvg_age,
            "bullish_fvg_size_atr": ss.bullish_fvg_size / a,
            "bearish_fvg_size_atr": ss.bearish_fvg_size / a,
            "inside_bullish_ob": int(ss.inside_bullish_ob),
            "inside_bearish_ob": int(ss.inside_bearish_ob),
            "bullish_ob_age": ss.bullish_ob_age,
            "bearish_ob_age": ss.bearish_ob_age,
            "bullish_ob_size_atr": ss.bullish_ob_size / a,
            "bearish_ob_size_atr": ss.bearish_ob_size / a,
            "had_bullish_sweep": int(ss.had_bullish_sweep_recent),
            "had_bearish_sweep": int(ss.had_bearish_sweep_recent),
            "last_sweep_depth_atr": ss.last_sweep_depth / a,
            "last_sweep_reversed": int(ss.last_sweep_reversed),
        }
        # HTF regimes
        for htf_min in htf_intervals_minutes:
            r = htf_regimes[htf_min][t]
            row[f"htf_{htf_min}_bull"] = 1 if r == "BULL" else 0
            row[f"htf_{htf_min}_bear"] = 1 if r == "BEAR" else 0
            row[f"htf_{htf_min}_range"] = 1 if r == "RANGE" else 0

        rows.append(row)

    df = pd.DataFrame(rows).set_index("timestamp")
    return df


FEATURE_COLUMNS_NUMERIC: list[str] = [
    "close", "atr", "atr_pct_of_price",
    "ret_1", "ret_4", "ret_16",
    "bbw", "rv_20", "rv_96", "atr_change_4",
    "body_to_range_3", "displacement_ratio",
    "vol_ratio_20", "vol_zscore_20",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "regime_bull", "regime_bear", "regime_range",
    "bars_since_last_event",
    "consecutive_hh", "consecutive_hl", "consecutive_lh", "consecutive_ll",
    "dist_to_swing_high_atr", "dist_to_swing_low_atr",
    "swing_high_age_bars", "swing_low_age_bars",
    "inside_bullish_fvg", "inside_bearish_fvg",
    "bullish_fvg_age", "bearish_fvg_age",
    "bullish_fvg_size_atr", "bearish_fvg_size_atr",
    "inside_bullish_ob", "inside_bearish_ob",
    "bullish_ob_age", "bearish_ob_age",
    "bullish_ob_size_atr", "bearish_ob_size_atr",
    "had_bullish_sweep", "had_bearish_sweep",
    "last_sweep_depth_atr", "last_sweep_reversed",
    "htf_60_bull", "htf_60_bear", "htf_60_range",
    "htf_240_bull", "htf_240_bear", "htf_240_range",
]
