"""Binance historical data loader (Binance Vision public dumps).

Downloads monthly zipped CSVs from https://data.binance.vision/data/spot/monthly/klines/...
Free, no auth required. Returns canonical Bar objects.
"""
from __future__ import annotations

import io
import logging
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

from trading_bot.bar import Bar

logger = logging.getLogger(__name__)

BINANCE_BASE_URL = "https://data.binance.vision/data/spot/monthly/klines"


# Binance kline CSV columns (12 fields, header-less)
_BINANCE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trade_count",
    "taker_buy_base", "taker_buy_quote", "ignore",
]


def _month_url(symbol: str, interval: str, year: int, month: int) -> str:
    return (
        f"{BINANCE_BASE_URL}/{symbol}/{interval}/"
        f"{symbol}-{interval}-{year:04d}-{month:02d}.zip"
    )


def _download_month(
    symbol: str, interval: str, year: int, month: int, cache_dir: Path | None = None
) -> pd.DataFrame:
    """Download one month of klines, return as DataFrame. Caches the raw zip."""
    url = _month_url(symbol, interval, year, month)
    cache_path: Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{symbol}-{interval}-{year:04d}-{month:02d}.zip"

    if cache_path is not None and cache_path.exists():
        with open(cache_path, "rb") as f:
            zip_bytes = f.read()
    else:
        logger.info("Fetching %s", url)
        resp = requests.get(url, timeout=60)
        if resp.status_code == 404:
            logger.warning("No data for %s %s %d-%02d", symbol, interval, year, month)
            return pd.DataFrame(columns=_BINANCE_COLUMNS)
        resp.raise_for_status()
        zip_bytes = resp.content
        if cache_path is not None:
            with open(cache_path, "wb") as f:
                f.write(zip_bytes)

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = zf.namelist()
        if not names:
            return pd.DataFrame(columns=_BINANCE_COLUMNS)
        with zf.open(names[0]) as csvfile:
            df = pd.read_csv(csvfile, header=None, names=_BINANCE_COLUMNS)
    # Some recent dumps have a header row; detect & drop.
    if df["open_time"].iloc[0] == "open_time":
        df = df.iloc[1:].reset_index(drop=True)
        for col in ["open", "high", "low", "close", "volume", "quote_volume"]:
            df[col] = df[col].astype(float)
        df["open_time"] = df["open_time"].astype("int64")
        df["close_time"] = df["close_time"].astype("int64")
        df["trade_count"] = df["trade_count"].astype("int64")
    return df


def _months_between(start: datetime, end: datetime) -> Iterable[tuple[int, int]]:
    cur = datetime(start.year, start.month, 1)
    end_anchor = datetime(end.year, end.month, 1)
    while cur <= end_anchor:
        yield cur.year, cur.month
        if cur.month == 12:
            cur = datetime(cur.year + 1, 1, 1)
        else:
            cur = datetime(cur.year, cur.month + 1, 1)


def load_binance_klines(
    symbol: str,
    interval: str,
    start: datetime,
    end: datetime,
    cache_dir: str | Path | None = "data_store/binance_cache",
) -> list[Bar]:
    """Load Binance spot klines as a list of Bar objects."""
    cache = Path(cache_dir) if cache_dir else None
    frames: list[pd.DataFrame] = []
    for year, month in _months_between(start, end):
        df = _download_month(symbol, interval, year, month, cache_dir=cache)
        if not df.empty:
            frames.append(df)
    if not frames:
        return []
    df = pd.concat(frames, ignore_index=True)
    # open_time is in ms
    df["open_time"] = df["open_time"].astype("int64")
    # Filter to the requested range
    start_ms = int(start.replace(tzinfo=timezone.utc).timestamp() * 1000)
    end_ms = int(end.replace(tzinfo=timezone.utc).timestamp() * 1000)
    df = df[(df["open_time"] >= start_ms) & (df["open_time"] <= end_ms)].copy()
    df = df.sort_values("open_time").drop_duplicates(subset=["open_time"]).reset_index(drop=True)

    bars: list[Bar] = []
    for _, row in df.iterrows():
        ts = datetime.fromtimestamp(int(row["open_time"]) / 1000, tz=timezone.utc)
        try:
            bars.append(
                Bar(
                    timestamp=ts,
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row["volume"]),
                    quote_volume=float(row["quote_volume"]),
                    trade_count=int(row["trade_count"]),
                )
            )
        except ValueError as e:
            logger.warning("Skipping malformed bar at %s: %s", ts, e)
    return bars
