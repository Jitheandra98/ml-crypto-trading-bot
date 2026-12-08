"""CLI: download Binance historical klines and cache them.

Usage:
    python scripts/download_data.py --symbol BTCUSDT --interval 15m \\
        --start 2023-01-01 --end 2024-12-31 --output data_store/btc_15m.parquet
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from trading_bot.bar import bars_to_dataframe
from trading_bot.data.binance_loader import load_binance_klines

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def parse_date(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Download Binance historical klines")
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--interval", default="15m")
    p.add_argument("--start", required=True, help="YYYY-MM-DD")
    p.add_argument("--end", required=True, help="YYYY-MM-DD")
    p.add_argument("--output", default="data_store/bars.parquet")
    p.add_argument("--cache-dir", default="data_store/binance_cache")
    args = p.parse_args(argv)

    bars = load_binance_klines(
        symbol=args.symbol, interval=args.interval,
        start=parse_date(args.start), end=parse_date(args.end),
        cache_dir=args.cache_dir,
    )
    if not bars:
        print("No bars downloaded — check date range / symbol / interval.", file=sys.stderr)
        return 1
    df = bars_to_dataframe(bars)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".parquet":
        df.to_parquet(out)
    elif out.suffix == ".csv":
        df.to_csv(out)
    else:
        df.to_parquet(out.with_suffix(".parquet"))
    print(f"Saved {len(bars)} bars to {out} (range {df.index[0]} .. {df.index[-1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
