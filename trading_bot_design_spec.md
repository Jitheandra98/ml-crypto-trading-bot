# Trading Bot — Design Specification

**Version:** 0.1 (initial design lock)
**Status:** Architecture complete, pre-implementation review
**Scope:** Fully automated intraday ML bot, BTC/ETH crypto, structure-based entries

---

## 1. Goal & Success Criteria

Build a fully automated intraday trading bot that:

- Trades BTC/ETH on 15-minute bars
- Predicts the path-dependent probability that a structure-based take-profit hits before a structure-based stop-loss
- Trades only when expected value justifies it (probability × payoff > risk)
- Uses ICT-style market structure (BOS / CHoCH) as its trade-geometry foundation
- Runs autonomously with hard risk limits

**Success criteria for going live (small size):**

- Walk-forward (out-of-sample) Sharpe ≥ 1.5 over 12+ months of held-out data
- Maximum drawdown ≤ 15% in walk-forward
- Calibration error (predicted P vs realized) ≤ 5 percentage points on held-out data
- Paper-trade hit rate within ±10% of backtest hit rate over 4 consecutive weeks
- Minimum 3 trades/week (ensures statistical relevance)

**Explicit non-goals:**

- High-frequency or sub-minute execution
- Market-making or liquidity provision
- Multi-asset portfolio optimization (single instrument at a time)
- Discretionary override during live operation

---

## 2. System Architecture

Six layers, each with a clean interface to the next:

```
┌──────────────────────────────────────────────────────────────┐
│  Data Layer                                                   │
│  Historical (Binance dumps) + Live (WebSocket) → unified bar  │
└────────────────────────────┬─────────────────────────────────┘
                             ▼
┌──────────────────────────────────────────────────────────────┐
│  Structure & Setup Detectors (pure functions, no lookahead)   │
│  Swings → BOS/CHoCH state machine → FVG / OB / Sweep flags    │
└────────────────────────────┬─────────────────────────────────┘
                             ▼
┌──────────────────────────────────────────────────────────────┐
│  Labeling Pipeline (offline only, training-time)              │
│  Triple-barrier: TP / SL / 8h timeout → 3-class label         │
└────────────────────────────┬─────────────────────────────────┘
                             ▼
┌──────────────────────────────────────────────────────────────┐
│  Feature Engineering (shared offline + online code path)      │
│  ~40-60 features, leakage-tested, snapshot-able               │
└────────────────────────────┬─────────────────────────────────┘
                             ▼
┌──────────────────────────────────────────────────────────────┐
│  Model + Decision Layer                                       │
│  LightGBM → calibrated P(TP) → EV filter → trade / skip       │
└────────────────────────────┬─────────────────────────────────┘
                             ▼
┌──────────────────────────────────────────────────────────────┐
│  Execution + Risk + Monitoring                                │
│  OMS → broker → reconciliation; kill switches; observability  │
└──────────────────────────────────────────────────────────────┘
```

**Key invariant:** The structure detector, setup detectors, and feature engineering modules run identically offline (training) and online (live). Same Python functions, same inputs, same outputs. This is the single most important design discipline — train/serve skew is the silent killer of ML trading systems.

---

## 3. Data Layer

### 3.1 Instruments & Bar Size

- **Primary:** BTC/USDT, 15-minute bars
- **Secondary (Phase 2):** ETH/USDT, same bar size
- **Bar boundaries:** UTC-aligned (00:00, 00:15, 00:30, …)

### 3.2 Historical Data Source

- **Source:** Binance Vision public dumps (https://data.binance.vision)
- **Coverage:** Available from 2017 for BTC, ~6+ years of 15m bars (~210k bars per asset)
- **Cost:** Free
- **Format:** CSV, OHLCV + quote volume + trade count

### 3.3 Live Data Source

- **Source:** Binance WebSocket `kline_15m` stream
- **Bar finalization rule:** Only act on the *closed* bar (`x: true` flag in Binance kline payload). Never trade on a forming bar.
- **Reconnection:** Exponential backoff with cap; on reconnect, gap-fill from REST `klines` endpoint to ensure no missing bars.

### 3.4 Train/Serve Identity Guarantee

- The bar object schema is identical in historical and live paths
- A single `Bar` dataclass / Pydantic model
- Live bars are persisted to the same store as historical, append-only
- Backfill from REST on any gap, validated by sequential timestamps

---

## 4. Structure Detector (the foundation)

### 4.1 Swing Point Definition

- **7-bar fractal:** 3 bars left, 3 bars right
- A bar is a **swing high** if its high is strictly greater than the highs of the 3 bars on each side
- A bar is a **swing low** if its low is strictly less than the lows of the 3 bars on each side
- **Confirmation lag:** A swing at bar `t` is only *confirmed* at bar `t+3` (when the 3rd right-side bar closes)

### 4.2 The Lookahead Discipline (critical)

When operating at bar `t`:

- Only swings confirmed by bar `t-3` are visible
- Features and decisions at bar `t` may reference swings up to bar `t-3` only
- Violating this is the most common ML-trading bug; bake a lookahead test into CI

### 4.3 BOS / CHoCH State Machine

**State variables** (all derived from confirmed swings only):

- `regime ∈ {BULL, BEAR, RANGE}` — current trend regime
- `last_swing_high` — most recent confirmed swing high (price + bar index)
- `last_swing_low` — most recent confirmed swing low (price + bar index)
- `last_bos_bar`, `last_choch_bar` — most recent break-of-structure / change-of-character events

**Break confirmation rule:** **Body break** — the candle's body (max of open/close on the relevant side) must close beyond the prior swing level. Wicks alone do not confirm.

**Transitions:**

| Current regime | Event                                                                   | New regime |
|----------------|-------------------------------------------------------------------------|------------|
| BULL           | Body close above `last_swing_high`                                       | BULL (BOS) |
| BULL           | Body close below `last_swing_low`                                        | BEAR (CHoCH) |
| BEAR           | Body close below `last_swing_low`                                        | BEAR (BOS) |
| BEAR           | Body close above `last_swing_high`                                       | BULL (CHoCH) |
| RANGE          | Body close above `last_swing_high`                                       | BULL (BOS) |
| RANGE          | Body close below `last_swing_low`                                        | BEAR (BOS) |

**Initialization:** `RANGE` at the start of data; transitions in once enough swings exist (bootstrap window of ~50 bars).

### 4.4 Output API

```python
StructureState:
  regime: Regime               # BULL / BEAR / RANGE
  last_swing_high: SwingPoint  # price, bar_idx, confirmed_at_bar
  last_swing_low: SwingPoint
  last_bos: Event | None
  last_choch: Event | None
  bars_since_last_event: int
```

A pure function: `compute_structure(bars: list[Bar]) -> list[StructureState]` returns one state per bar, computed using only past + currently-visible-confirmed information.

---

## 5. Setup Detectors

Three independent pure functions, each annotating bars with setup metadata. Model sees all three as features and decides which (if any) gives an edge.

### 5.1 Fair Value Gap (FVG)

- A bullish FVG forms over 3 consecutive bars where bar 1 high < bar 3 low (a gap exists between bar 1 high and bar 3 low)
- A bearish FVG is the inverse
- **Mitigation:** FVG is "filled" once price closes back through it
- **Freshness:** Track bars-since-formation for each unfilled FVG
- **Output:** Per-bar flags — `inside_bullish_fvg`, `inside_bearish_fvg`, `fvg_size`, `fvg_age_bars`, `fvg_distance_to_mid`

### 5.2 Order Block (OB)

- Bullish OB: the last down-close candle before a body-break above a prior swing high
- Bearish OB: the last up-close candle before a body-break below a prior swing low
- **Validity:** OB remains valid until price closes through its opposite extreme
- **Output:** `inside_bullish_ob`, `inside_bearish_ob`, `ob_size`, `ob_age_bars`

### 5.3 Liquidity Sweep

- Bullish sweep: bar wicks below `last_swing_low` then closes back above it within the same bar
- Bearish sweep: bar wicks above `last_swing_high` then closes back below it
- **Magnitude:** sweep depth in ATR units
- **Reversal confirmation:** next bar closes in opposite direction to the sweep
- **Output:** `had_bullish_sweep_t-1`, `had_bearish_sweep_t-1`, `sweep_depth_atr`, `sweep_reversed_next_bar`

---

## 6. Triple-Barrier Labeling

Pure offline (training-time) component. Generates `(features_at_t, label)` pairs for supervised learning.

### 6.1 Candidate Entry Rule

At bar `t`, an entry is *considered* if:

- `regime = BULL` and any bullish setup flag is true → consider **long**
- `regime = BEAR` and any bearish setup flag is true → consider **short**
- Otherwise → no candidate, no row generated

### 6.2 TP / SL from Structure

For a long candidate at bar `t`:

- **SL** = `last_swing_low.price − buffer` (buffer = 0.1 × ATR_14, prevents wick-trip on identical lows)
- **TP** = `last_swing_high.price + buffer` (the BSL pool above)

For a short, inverse.

If `TP_distance / SL_distance < 1.0` (R:R below 1:1), still record the row — the model will learn that low-R:R setups have to clear a higher P(TP) bar to be tradable. The EV filter handles rejection downstream.

### 6.3 Forward Walk

From `t+1` onward, for up to **32 bars** (8 hours on 15m):

```
for bar in bars[t+1 : t+33]:
    if bar.high >= TP and bar.low <= SL:
        # Both hit same bar — conservative: assume SL hit first
        label = 0
        break
    elif bar.high >= TP:
        label = 1   # TP hit
        break
    elif bar.low <= SL:
        label = 0   # SL hit
        break
else:
    label = 2       # Timeout / neither
```

**Conservative tie-break rationale:** Without tick data we cannot know intra-bar order. Assuming SL-first is pessimistic, which biases the model toward higher-conviction trades. (We can revisit with tick-resolution backtesting later.)

### 6.4 Output

For each labeled row:

```
{
  bar_idx_t,
  direction: "LONG" | "SHORT",
  features: dict[str, float],
  proposed_tp_price, proposed_sl_price,
  proposed_rr,
  label: 0 | 1 | 2,
  resolved_at_bar_offset: int (1-32) or None
}
```

### 6.5 Class Balance Expectations

With 8h time barrier and structure-based stops, expect roughly:

- Label 1 (TP): 30-45%
- Label 0 (SL): 35-50%
- Label 2 (timeout): 10-25%

These are estimates — actual distribution measured in Phase 1 informs class weighting and threshold tuning.

---

## 7. Feature Engineering (~40-60 features)

All features computed with the same code offline and online. No lookahead. Each feature documented with: definition, computation window, expected range, leakage test.

### 7.1 Structure Features (8-12)

- `regime` (one-hot: BULL, BEAR, RANGE)
- `bars_since_last_bos`, `bars_since_last_choch`
- `dist_to_last_swing_high_atr`, `dist_to_last_swing_low_atr`
- `swing_high_age_bars`, `swing_low_age_bars`
- `consecutive_hh_count`, `consecutive_hl_count` (for trend strength)

### 7.2 Setup Features (10-15)

For each of FVG / OB / Sweep:

- Binary flag (inside / present)
- Age in bars
- Size in ATR units
- Distance from current price to setup mid

### 7.3 Price Action (8-10)

- Returns: `ret_1`, `ret_4`, `ret_16` (15m, 1h, 4h)
- Body-to-range ratio of last 3 bars
- Wick imbalance of last 3 bars
- Displacement: max body / mean body of last 20 bars

### 7.4 Volatility / Regime (5-8)

- `atr_14`, `atr_14_pct_of_price`
- `atr_change_4` (ATR delta over last hour)
- `bbw_20` (Bollinger Band Width)
- `realized_vol_20`, `realized_vol_96` (5h, 24h)

### 7.5 Volume (4-6)

- `volume_ratio_20` (current vs 20-bar mean)
- `volume_zscore_96`
- `cumulative_delta_20` (if buy/sell volume separable from data)
- `volume_at_recent_swing_high`, `_low` (proxy for liquidity at structural levels)

### 7.6 Time / Session (4)

- `hour_of_day_sin`, `hour_of_day_cos` (cyclic encoding)
- `day_of_week_sin`, `day_of_week_cos`
- (Crypto is 24/7 but volatility regimes vary by session)

### 7.7 Multi-Timeframe (4-6)

- `htf_regime_1h` (one-hot: bull/bear/range computed on 1h structure)
- `htf_regime_4h`
- `htf_dist_to_swing_high_atr_1h`
- `htf_dist_to_swing_low_atr_1h`

### 7.8 Trade Geometry (4)

- `proposed_tp_distance_atr`
- `proposed_sl_distance_atr`
- `proposed_rr` (ratio)
- `proposed_risk_pct` (constant per trade if fixed-risk sizing — may exclude as redundant)

### 7.9 Leakage Tests (mandatory in CI)

- For each feature, assert that `feature(bars[:t+1]) == feature(bars)[t]` — i.e., computing on a truncated history gives the same value as computing on full history sliced at `t`
- Run on a random sample of features × bars before any model training

---

## 8. Model

### 8.1 Choice

- **Baseline:** LightGBM, 3-class classification (label 0 / 1 / 2)
- **Why:** Handles tabular features well, fast iteration, native categorical support, robust to feature scaling, mature calibration story
- **Alternatives to revisit later:** XGBoost (similar), CatBoost (better with high-cardinality categoricals), small MLP (only if features become very high-dimensional)

### 8.2 Calibration

- Raw LightGBM probabilities are not well-calibrated for sparse / imbalanced classes
- Apply **isotonic regression** as a post-hoc calibrator on a held-out calibration fold
- Track calibration curve (predicted P bins vs realized frequency); recalibrate quarterly in production

### 8.3 Cross-Validation

**Walk-forward with purging and embargo** (per López de Prado, *Advances in Financial Machine Learning*):

- Split data into N sequential folds (e.g., 6-month folds)
- For fold `i`: train on folds `0..i-1`, validate on fold `i`
- **Purge:** Remove training samples whose label-resolution window overlaps the validation window (avoids using a sample whose outcome is partially within the validation set)
- **Embargo:** Drop the first M bars of each validation fold (avoids contamination from auto-correlation across the boundary)

### 8.4 Class Imbalance

- Use `class_weight` in LightGBM proportional to inverse class frequency
- Or, use focal-loss-style weighting if minority class accuracy still suffers
- Stratified sampling within folds when possible

### 8.5 Hyperparameter Search

- Bayesian optimization (Optuna) over: `num_leaves`, `learning_rate`, `feature_fraction`, `bagging_fraction`, `min_data_in_leaf`, `lambda_l1/l2`
- Search budget: 100-200 trials per fold-aggregate
- Objective: out-of-fold AUC for class 1 (TP), with calibration penalty

### 8.6 Outputs

For each candidate setup at inference time:

- `P(TP)`, `P(SL)`, `P(timeout)` — calibrated probabilities summing to 1

---

## 9. Decision Layer

### 9.1 Expected Value Filter

For a long candidate:

```
R = proposed_tp_distance / proposed_sl_distance
EV = P(TP) × R − P(SL) × 1  + P(timeout) × timeout_payoff_estimate
```

Where `timeout_payoff_estimate` ≈ 0 (assume timeout exits flat at last close, conservative).

**Trade rule:** Take the trade if `EV > EV_threshold`, where `EV_threshold` is selected on validation data to maximize Sortino (or risk-adjusted return), typical range 0.15-0.30.

### 9.2 Position Sizing

**Fixed fractional risk:**

- Risk per trade = 0.5% of account equity (configurable)
- Position size = `risk_per_trade / sl_distance_in_price`
- Hard cap: position notional ≤ 25% of account equity (single-asset concentration limit)

### 9.3 Concurrent Trade Rules

- Maximum 1 open position per instrument
- New entry only if no position currently open in that instrument
- (Phase-2: cross-asset capital allocation)

---

## 10. Backtester

### 10.1 Execution Realism

- **Entry:** at the close of the signal bar (no peeking forward, no lookahead within the bar)
- **TP/SL fills:** assume mid-touch fills with conservative slippage
- **Fees:** Binance taker fee 0.10% per side (we cross the spread for both entry and TP/SL)
- **Slippage model:** `slippage = max(0.5 × ATR_recent, 1 tick)` — adverse to position
- **Latency:** model 1.5-second decision-to-order-ack delay; assume bar-close price + slippage as fill

### 10.2 Outputs

Per-fold and aggregate:

- Equity curve, drawdown curve
- Sharpe, Sortino, Calmar
- Hit rate, profit factor, expectancy in R
- Avg win / avg loss in R
- Max drawdown (depth and duration)
- Trade count per regime (BULL / BEAR / RANGE)
- By-setup-type breakdown (FVG-only, OB-only, Sweep-only, multi-flag)
- Calibration curve on held-out predictions

### 10.3 Regression Tests

- Backtest on a frozen historical window must produce identical results across runs (no nondeterminism from feature engineering, model inference)
- Fix random seeds for any stochastic components

---

## 11. Live Execution

### 11.1 Broker Choice

- **Phase 1 (paper):** Binance testnet, REST + WebSocket
- **Phase 2 (live small):** Binance spot or Alpaca crypto (Alpaca = simpler tax, no exchange account; Binance = more liquidity)

### 11.2 Order Management

- Client order IDs assigned by us, UUID-based (idempotency)
- All entries are limit orders at last close; cancel-and-replace if not filled within 1 bar
- TP and SL placed as OCO (one-cancels-other) immediately after entry fill
- Position state always reconciled from broker on bot restart, never trusted from local memory

### 11.3 Failure Modes & Handling

| Failure                          | Handling                                              |
|----------------------------------|-------------------------------------------------------|
| WebSocket disconnect             | Reconnect with backoff; gap-fill via REST              |
| REST timeout                     | Retry 3× with exponential backoff; then alert + halt   |
| Order rejected (insufficient bal)| Halt new entries; alert; continue managing open pos    |
| Partial fill                     | Resize TP/SL to filled qty; flag for review            |
| Bot crash mid-trade              | On restart: reconcile from broker, restore TP/SL state |

---

## 12. Risk & Safety Layer

### 12.1 Hard Kill Switches

| Trigger                                         | Action                          |
|-------------------------------------------------|----------------------------------|
| Daily realized loss ≥ 3% of account              | Halt new entries until next day  |
| 5 consecutive losing trades                      | Halt new entries until manual reset |
| Equity drawdown ≥ 10% from rolling 30-day high   | Halt entirely; alert; require manual restart |
| WebSocket gap > 5 minutes                        | Halt new entries; alert          |
| Model error / prediction NaN                     | Halt new entries; alert          |

### 12.2 Model Health Monitoring

- Live calibration tracking: rolling 100-trade calibration curve vs trained calibration
- Alert if Brier score drifts > 20% from training baseline
- Auto-halt if drift > 40%

### 12.3 Manual Controls

- Single-command kill switch (file-based: `touch HALT` to stop new entries)
- Single-command flatten (`touch FLATTEN` to close all positions market)

---

## 13. Monitoring & Observability

- **Structured logs:** JSON lines, one event per signal/trade/order, queryable with jq or shipped to a log store
- **Trade log:** persisted to SQLite (Phase 1) or Postgres (Phase 2+) — one row per trade with all features at signal time, predicted P, actual outcome
- **Metrics dashboard:** simple FastAPI + HTML page showing equity curve, recent trades, current open position, kill-switch status
- **Alerts:** Telegram bot for kill-switch triggers, broker errors, daily summary

---

## 14. Tech Stack & Project Layout

### 14.1 Stack

- Python 3.11+
- `polars` for data wrangling (faster than pandas, lazy execution helps with large historical sets)
- `lightgbm` for the model
- `optuna` for hyperparameter search
- `scikit-learn` for calibration, walk-forward splits
- `binance-connector` (or `ccxt` for broker abstraction) for broker API
- `websockets` for live feed
- `fastapi` + `uvicorn` for the monitoring dashboard
- `sqlite3` (Phase 1) or `psycopg` + Postgres (Phase 2+) for persistence
- `pytest` for everything testable
- `docker-compose` for the live stack

### 14.2 Repo Layout

```
trading_bot/
├── data/
│   ├── ingestion/        # Binance dump downloader, WebSocket adapter
│   └── store/            # SQLite/Postgres schema, repos
├── core/
│   ├── bar.py            # Bar dataclass (the universal data unit)
│   ├── structure.py      # Swing detector, BOS/CHoCH state machine
│   ├── setups.py         # FVG, OB, Liquidity Sweep detectors
│   └── features.py       # All ~40-60 features, leakage-tested
├── labeling/
│   └── triple_barrier.py
├── model/
│   ├── train.py          # Walk-forward training, calibration
│   ├── predict.py        # Inference wrapper
│   └── artifacts/        # Saved models + calibrators (versioned)
├── decision/
│   ├── ev_filter.py
│   └── sizing.py
├── backtest/
│   └── engine.py         # Realistic backtester
├── live/
│   ├── oms.py            # Order management
│   ├── risk.py           # Kill switches
│   └── runner.py         # Main live loop
├── monitoring/
│   ├── api.py            # FastAPI dashboard
│   └── alerts.py
├── tests/
│   ├── test_lookahead.py # Critical: feature leakage tests
│   ├── test_structure.py
│   └── ...
├── configs/
│   └── default.yaml
├── docker-compose.yml
└── pyproject.toml
```

---

## 15. Phase Plan

| Phase | Deliverable                                                       | Duration |
|-------|-------------------------------------------------------------------|----------|
| 1     | Data ingestion + structure detector, visually validated           | 5-7 days |
| 2     | Setup detectors (FVG, OB, Sweep) with unit tests                  | 3-5 days |
| 3     | Triple-barrier labeling pipeline, first labeled dataset           | 3 days   |
| 4     | Feature engineering, leakage tests passing                        | 5 days   |
| 5     | Baseline model, walk-forward CV, calibration                      | 5-7 days |
| 6     | Realistic backtester, EV filter sweep, full performance report    | 5 days   |
| 7     | Live execution + risk + monitoring; paper trade on testnet        | 7 days   |
| 8     | 4-week paper validation → live with 0.25% risk per trade          | 30 days  |

**Realistic time to first live trade with small size:** ~6-8 weeks of focused work.

---

## 16. Open Questions & Risks

| # | Question / Risk                                                                              | Resolution Plan                                          |
|---|-----------------------------------------------------------------------------------------------|----------------------------------------------------------|
| 1 | Crypto regime stationarity — model trained on bull-market data may fail in regime change      | Walk-forward across 2018, 2022 bear markets; regime-stratified performance reports |
| 2 | Class imbalance with structural stops — actual TP/SL/timeout distribution unknown until built | Measured in Phase 3; class weights tuned in Phase 5      |
| 3 | Calibration drift in production                                                              | Quarterly recalibration job; live calibration monitoring |
| 4 | Binance specifically — fee tier, liquidity, future API/regulatory changes                     | Abstract broker via `ccxt`-style interface; plan for switching |
| 5 | Multi-class vs binary (TP-vs-rest) — which gives better EV filter                             | A/B test both in Phase 5                                  |
| 6 | "Both hit same bar" tie-break with bar-resolution data biases model — acceptable for v1?      | Yes for v1; revisit with tick data in v2                 |
| 7 | Single instrument concentration risk vs portfolio diversification                             | Out of scope for v1; consider after v1 validates         |

---

## 17. Acceptance Criteria for Going Live

Before any live capital deployment beyond minimum testnet:

- [ ] Walk-forward Sharpe ≥ 1.5 on ≥ 12 months of out-of-sample data
- [ ] Maximum drawdown ≤ 15% in walk-forward
- [ ] Calibration error ≤ 5pp on held-out predictions
- [ ] All lookahead/leakage CI tests passing
- [ ] Paper-trade hit rate within ±10% of backtest, sustained 4 weeks
- [ ] All hard kill switches manually triggered and verified
- [ ] Reconciliation tested by killing the bot mid-trade and restarting
- [ ] Disaster runbook written (what to do when X breaks)

---

## Document Status

This is a **design lock** — the architectural decisions above should not change without a written amendment. Implementation details inside each module remain open.

Next step on approval: begin Phase 1 (data ingestion + structure detector).
