# trading_bot

Fully automated intraday ML trading bot. Trades BTC/ETH on 15-minute bars
using ICT-style market structure (BOS / CHoCH) for trade geometry, with a
calibrated LightGBM model predicting `P(TP-before-SL)` and an EV filter
deciding when to act.

> **Status:** Implementation complete; passing 48/48 unit tests including
> lookahead/leakage tests. **Not yet validated on real data.** Do not deploy
> live capital before working through the going-live checklist below.

---

## What this is

This repo is the realization of [`trading_bot_design_spec.md`](./trading_bot_design_spec.md).
Six layers, each in its own subpackage:

| Layer        | Module                          | Responsibility                                  |
|--------------|---------------------------------|-------------------------------------------------|
| Data         | `trading_bot.data`              | Binance Vision dump downloader, Bar dataclass   |
| Structure    | `trading_bot.core.structure`    | Swing detection + BOS/CHoCH state machine       |
| Setups       | `trading_bot.core.setups`       | FVG, Order Block, Liquidity Sweep detectors     |
| Features     | `trading_bot.core.features`     | ~50 features, lookahead-tested                  |
| Labeling     | `trading_bot.labeling`          | Triple-barrier labels (offline only)            |
| Model        | `trading_bot.model`             | Walk-forward CV + isotonic-calibrated LightGBM  |
| Decision     | `trading_bot.decision`          | EV filter + fixed-fractional sizing             |
| Backtest     | `trading_bot.backtest`          | Event-driven backtester w/ fees + slippage      |
| Live         | `trading_bot.live`              | OMS, risk layer, async runner                   |
| Monitoring   | `trading_bot.monitoring`        | FastAPI state endpoints                         |

The core invariant: the structure detector, setup detectors, and feature
engineering modules run **identically** offline and online. This is the
train/serve identity guarantee in code form.

---

## Install

```bash
git clone <wherever you put it> trading_bot
cd trading_bot
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Python 3.11 or newer required.

---

## Quickstart — run the synthetic demo

The fastest way to verify the whole pipeline works:

```bash
python scripts/demo.py
```

This generates 4000 synthetic bars, runs the full pipeline (structure →
setups → features → labels → train → save → reload → backtest), and prints
metrics. No internet, no API, no real data.

Note: the backtest in `demo.py` is in-sample (trained and tested on the same
synthetic series), so its hit rate / Sharpe are inflated. It exists to prove
the plumbing works, not to demonstrate edge.

---

## Running the test suite

```bash
pytest
```

48 tests, including the critical `tests/test_lookahead.py` suite that
verifies features computed on `bars[:t+1]` match features at index `t`
computed on the full series. **A failure here is a leakage bug — fix
before doing anything else.**

---

## Real-data workflow

### 1. Download historical bars

```bash
python scripts/download_data.py \
    --symbol BTCUSDT --interval 15m \
    --start 2022-01-01 --end 2024-12-31 \
    --output data_store/btc_15m.parquet
```

Pulls free public dumps from `data.binance.vision`. Caches the raw zips in
`data_store/binance_cache/`.

### 2. Train

```bash
python scripts/train_model.py \
    --bars data_store/btc_15m.parquet \
    --config configs/default.yaml \
    --model-dir model_artifacts/btc_15m_v1
```

Runs structure → setups → features → labels → walk-forward CV with embargo
→ final fit → isotonic calibration → save. Training logs the per-fold
log-loss, accuracy, and Brier score on the P(TP) head.

### 3. Backtest

```bash
python scripts/run_backtest.py \
    --bars data_store/btc_15m.parquet \
    --config configs/default.yaml \
    --model-dir model_artifacts/btc_15m_v1 \
    --equity-out outputs/equity.csv \
    --trades-out outputs/trades.csv
```

Prints n_trades, hit_rate, avg_r, profit_factor, Sharpe, Sortino, max DD,
final equity, total return.

> ⚠️ **Honest backtests train and test on different time slices.** Train on
> `bars[2022-01:2024-06]` and backtest on `bars[2024-06:2024-12]`. Doing
> both on the same range is meaningless.

### 4. Paper trade live

```bash
python scripts/run_live.py \
    --config configs/default.yaml \
    --model-dir model_artifacts/btc_15m_v1
```

Connects to Binance public WebSocket, processes each closed bar, and routes
orders through `PaperBroker` (in-memory only — no real money is at risk).

To intervene: `touch HALT` (block new entries) or `touch FLATTEN` (close
open position immediately on next bar).

### 5. Monitor

```bash
uvicorn trading_bot.monitoring.api:app --port 8000
```

`GET /health` and `GET /state` return JSON. Wire `app.state.ctx` to your
running `LiveContext` to get real data.

---

## Model lifecycle (MLOps)

Training a model is half the job; the other half is knowing which model is live, why, and when it stops working.

| Part | File | What it does |
|---|---|---|
| Experiment tracking | `trading_bot/mlops/tracking.py` | Logs every run's config, per-fold log loss / accuracy / Brier, and the model files to MLflow (SQLite backend) |
| Registry + promotion gate | `trading_bot/mlops/registry.py` | Each trained model becomes a numbered version. It is promoted to `approved` only if it beats the current approved model's validation log loss without worse calibration; a forced promotion is labelled as such |
| Prediction service | `trading_bot/serve/api.py` | FastAPI `/predict` (batch up to 5,000 rows) returns calibrated P(SL), P(TP), P(timeout) and expected R; `/model` shows the live version and metrics; `/reload` swaps models without a restart; latency in an `X-Inference-ms` header |
| Drift checks | `trading_bot/mlops/drift.py` | Population Stability Index per feature (OK / WATCH / ALERT) and expected calibration error, to see when live data stops looking like training data |
| Container + CI | `Dockerfile`, `.github/workflows/ci.yml` | Image for the prediction service; all tests on every push |

```bash
python scripts/train_model.py --bars data_store/btc_15m.parquet --model-dir model_artifacts/v_new \
    --registry model_registry --mlflow          # train, track, register, promote if better
mlflow ui --backend-store-uri sqlite:///mlflow.db
MODEL_REGISTRY=model_registry uvicorn trading_bot.serve.api:app --port 8100
```

## Configuration

`configs/default.yaml` is the single source of truth. Override per-run by
copying it and passing `--config`. Notable knobs:

- `structure.swing_left/right`: 7-bar fractal default (3,3)
- `labeling.time_barrier_bars`: 32 = 8 hours on 15m
- `decision.ev_threshold`: trades only taken when `EV > 0.20`
- `decision.min_predicted_p_tp`: hard floor (default 0.45)
- `decision.risk_per_trade_pct`: 0.5% of equity per trade
- `backtest.taker_fee_pct`: Binance taker fee 0.10%
- `backtest.slippage_atr_mult`: adverse fill = 0.5 × ATR
- `risk.daily_loss_limit_pct`: 3% halt threshold
- `risk.consecutive_loss_limit`: 5-loss halt

---

## Going-live checklist

Before sending any real orders:

- [ ] All 48 unit tests pass (`pytest`).
- [ ] Walk-forward backtest on **out-of-sample** data shows Sharpe ≥ 1.5
      and max DD ≤ 15% over ≥ 12 months.
- [ ] Calibration error on held-out predictions ≤ 5pp (compare predicted
      P(TP) bins to realized hit rate).
- [ ] Paper trade for ≥ 4 weeks; hit rate within ±10% of backtest hit rate.
- [ ] All hard kill switches manually triggered and verified.
- [ ] Reconciliation tested: kill the bot mid-trade, restart, confirm it
      recovers position state from the broker (not local memory).
- [ ] Disaster runbook written (what to do when X breaks).
- [ ] Replace `PaperBroker` with a real `BrokerClient` only after the
      above are all checked.

---

## Repo layout

```
trading_bot/
├── README.md                          # this file
├── pyproject.toml                     # package metadata
├── requirements.txt                   # dependencies
├── trading_bot_design_spec.md         # the architectural design doc
├── configs/default.yaml               # central config
├── trading_bot/                       # importable package
│   ├── bar.py                         # Bar dataclass
│   ├── data/binance_loader.py
│   ├── core/structure.py              # the foundation
│   ├── core/setups.py
│   ├── core/features.py
│   ├── labeling/triple_barrier.py
│   ├── model/train.py                 # walk-forward CV + LGB
│   ├── model/predict.py               # inference wrapper
│   ├── decision/ev_filter.py
│   ├── decision/sizing.py
│   ├── backtest/engine.py
│   ├── live/risk.py                   # kill switches
│   ├── live/oms.py                    # broker abstraction + PaperBroker
│   ├── live/runner.py                 # wires it all together
│   └── monitoring/api.py              # FastAPI dashboard
├── scripts/
│   ├── demo.py                        # synthetic-data smoke test
│   ├── download_data.py               # fetch Binance klines
│   ├── train_model.py                 # train + save artifacts
│   ├── run_backtest.py                # backtest a saved model
│   └── run_live.py                    # paper-trade via WebSocket
└── tests/                             # 48 unit tests
    ├── conftest.py
    ├── test_bar.py
    ├── test_structure.py
    ├── test_setups.py
    ├── test_features.py
    ├── test_lookahead.py              # CRITICAL — leakage tests
    ├── test_labeling.py
    ├── test_decision.py
    ├── test_risk.py
    └── test_backtest.py
```

---

## Notes & caveats

- **The model in `demo.py` is meaningless.** It trains and tests on the same
  synthetic data. Real evaluation requires walk-forward on real BTC data.
- **Tie-break is conservative on purpose.** When TP and SL appear to hit on
  the same bar, SL wins. Without tick data we can't know intra-bar order;
  this assumption biases the model toward higher-conviction setups.
- **Order Block detection is a coarse first cut** — anchored to BOS events
  with a fixed lookback window. Refine before going live.
- **`PaperBroker` does not simulate slippage or queue dynamics.** That is
  the backtester's job. Don't use the live runner's metrics as a backtest.
- **Binance regulations vary by jurisdiction.** Check that you can legally
  use the spot API where you live before connecting a real broker.

---

## License

Specify a license in this section (e.g. MIT, Apache 2.0, or proprietary)
before sharing.


## About

Built by Jitheandra Subramaniam with AI coding agents, directed and reviewed by me. Part of my portfolio: [github.com/Jitheandra98](https://github.com/Jitheandra98).

© 2026 Jitheandra Subramaniam. All rights reserved. This code is shared for viewing; no license to copy, modify or redistribute it is granted.
