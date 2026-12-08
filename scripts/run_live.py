"""CLI: run the bot live (paper broker by default).

Usage:
    python scripts/run_live.py --config configs/default.yaml \\
        --model-dir model_artifacts/btc_15m_v1

This connects to Binance public WebSocket for the configured symbol, processes
each closed bar through the pipeline, and routes orders through PaperBroker.
A real broker is a drop-in replacement of the BrokerClient.

SAFETY: this script will NEVER place real orders unless you explicitly modify
it to instantiate a live broker. Even then, ensure you have read and accepted
the risks documented in README.md.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import websockets
import yaml

from trading_bot.bar import Bar
from trading_bot.core.structure import StructureDetector
from trading_bot.live.oms import PaperBroker
from trading_bot.live.risk import RiskLimits, RiskManager
from trading_bot.live.runner import LiveContext, step
from trading_bot.model.predict import Predictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


async def consume_klines(symbol: str, interval: str, ctx: LiveContext) -> None:
    url = f"wss://stream.binance.com:9443/ws/{symbol.lower()}@kline_{interval}"
    log.info("Connecting to %s", url)
    backoff = 1
    while True:
        try:
            async with websockets.connect(url, ping_interval=20) as ws:
                backoff = 1
                async for raw in ws:
                    payload = json.loads(raw)
                    k = payload.get("k", {})
                    if not k.get("x"):  # only act on closed bars
                        continue
                    bar = Bar(
                        timestamp=datetime.fromtimestamp(k["t"] / 1000, tz=timezone.utc),
                        open=float(k["o"]), high=float(k["h"]),
                        low=float(k["l"]), close=float(k["c"]),
                        volume=float(k["v"]),
                        quote_volume=float(k.get("q", 0.0) or 0.0),
                        trade_count=int(k.get("n", 0) or 0),
                    )
                    event = step(ctx, bar)
                    log.info("step: %s", json.dumps(event, default=str))
        except Exception as e:
            log.exception("WebSocket error: %s — reconnecting in %ds", e, backoff)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--model-dir", required=True)
    args = p.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text())
    sym = cfg["instrument"]["symbol"]
    interval = f"{cfg['instrument']['bar_minutes']}m"

    initial_equity = cfg["backtest"]["initial_equity"]
    broker = PaperBroker(starting_equity=initial_equity)
    predictor = Predictor(args.model_dir)
    risk = RiskManager(
        initial_equity=initial_equity,
        limits=RiskLimits(
            daily_loss_pct=cfg["risk"]["daily_loss_limit_pct"],
            consecutive_loss_limit=cfg["risk"]["consecutive_loss_limit"],
            rolling_dd_pct=cfg["risk"]["rolling_dd_limit_pct"],
            ws_gap_seconds_limit=cfg["risk"]["ws_gap_seconds_limit"],
        ),
    )
    detector = StructureDetector(
        swing_left=cfg["structure"]["swing_left"],
        swing_right=cfg["structure"]["swing_right"],
        break_rule=cfg["structure"]["break_rule"],
    )
    ctx = LiveContext(
        config=cfg, broker=broker, predictor=predictor, risk=risk,
        detector=detector, bars=[],
    )

    log.info("Starting live runner for %s %s — PAPER mode", sym, interval)
    log.info("Equity: $%.2f. Place HALT or FLATTEN file in cwd to intervene.",
             initial_equity)
    try:
        asyncio.run(consume_klines(sym, interval, ctx))
    except KeyboardInterrupt:
        log.info("Stopped by user. Final equity: $%.2f", broker.get_equity())
    return 0


if __name__ == "__main__":
    sys.exit(main())
