"""Public $0.00/mo Crypto Spot daily OHLCV ingestor (Binance data-api + Coinbase Exchange fallback)."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx

from src.etl.duckdb_loader import load_rows_to_duckdb

logger = logging.getLogger("swango.etl.crypto")

BINANCE_PUBLIC_KLINES_URL = "https://data-api.binance.vision/api/v3/klines"
COINBASE_PUBLIC_CANDLES_URL = "https://api.exchange.coinbase.com/products/{symbol}-USD/candles"

# Curated top liquid crypto spot symbols (zero API keys, public endpoints)
DEFAULT_CRYPTO_UNIVERSE: tuple[str, ...] = (
    "BTC",
    "ETH",
    "SOL",
    "BNB",
    "XRP",
    "ADA",
    "AVAX",
    "LINK",
    "DOT",
    "DOGE",
    "LTC",
    "UNI",
    "ATOM",
    "NEAR",
    "APT",
    "ARB",
    "OP",
    "SUI",
    "MATIC",
    "AAVE",
    "MKR",
    "RENDER",
    "INJ",
    "FIL",
    "XLM",
    "HBAR",
    "ETC",
    "BCH",
    "USDC",
    "USDT",
)


@dataclass(slots=True)
class CryptoOhlcvRecord:
    trade_date: date
    symbol: str
    quote_asset: str
    open_usd: float
    high_usd: float
    low_usd: float
    close_usd: float
    volume_base: float
    volume_quote_usd: float
    source: str

    def to_bq_row(self) -> dict[str, Any]:
        return {
            "trade_date": self.trade_date.isoformat(),
            "symbol": self.symbol,
            "quote_asset": self.quote_asset,
            "open_usd": round(self.open_usd, 8),
            "high_usd": round(self.high_usd, 8),
            "low_usd": round(self.low_usd, 8),
            "close_usd": round(self.close_usd, 8),
            "volume_base": round(self.volume_base, 8),
            "volume_quote_usd": round(self.volume_quote_usd, 4),
            "source": self.source,
        }


def parse_binance_klines(symbol: str, payload: list[list[Any]], quote_asset: str = "USDT") -> list[CryptoOhlcvRecord]:
    """Parse Binance `data-api.binance.vision/api/v3/klines` daily arrays into typed OHLCV records."""
    clean_symbol = symbol.strip().upper()
    records: list[CryptoOhlcvRecord] = []
    for kline in payload:
        if not isinstance(kline, list) or len(kline) < 8:
            continue
        try:
            open_ms = int(kline[0])
            trade_dt = datetime.fromtimestamp(open_ms / 1000.0, tz=UTC).date()
            open_p = float(kline[1])
            high_p = float(kline[2])
            low_p = float(kline[3])
            close_p = float(kline[4])
            vol_base = float(kline[5])
            vol_quote = float(kline[7])
            if close_p <= 0:
                continue
            records.append(
                CryptoOhlcvRecord(
                    trade_date=trade_dt,
                    symbol=clean_symbol,
                    quote_asset=quote_asset,
                    open_usd=open_p,
                    high_usd=high_p,
                    low_usd=low_p,
                    close_usd=close_p,
                    volume_base=vol_base,
                    volume_quote_usd=vol_quote,
                    source="binance_public_vision",
                )
            )
        except (TypeError, ValueError):
            continue
    return records


def parse_coinbase_candles(symbol: str, payload: list[list[Any]]) -> list[CryptoOhlcvRecord]:
    """Parse Coinbase Exchange public candles `[time, low, high, open, close, volume]`."""
    clean_symbol = symbol.strip().upper()
    records: list[CryptoOhlcvRecord] = []
    for row in payload:
        if not isinstance(row, list) or len(row) < 6:
            continue
        try:
            ts = int(row[0])
            trade_dt = datetime.fromtimestamp(ts, tz=UTC).date()
            low_p, high_p, open_p, close_p, vol_base = (
                float(row[1]),
                float(row[2]),
                float(row[3]),
                float(row[4]),
                float(row[5]),
            )
            if close_p <= 0:
                continue
            records.append(
                CryptoOhlcvRecord(
                    trade_date=trade_dt,
                    symbol=clean_symbol,
                    quote_asset="USD",
                    open_usd=open_p,
                    high_usd=high_p,
                    low_usd=low_p,
                    close_usd=close_p,
                    volume_base=vol_base,
                    volume_quote_usd=round(vol_base * close_p, 4),
                    source="coinbase_public_exchange",
                )
            )
        except (TypeError, ValueError):
            continue
    return sorted(records, key=lambda r: r.trade_date)


async def fetch_crypto_daily_ohlcv(
    symbol: str,
    days: int = 365,
    client: httpx.AsyncClient | None = None,
) -> list[CryptoOhlcvRecord]:
    """Fetch public daily OHLCV candles from Binance public market data with Coinbase Exchange fallback."""
    clean = symbol.strip().upper()
    if clean in {"USDT", "USDC"}:
        today = datetime.now(tz=UTC).date()
        return [
            CryptoOhlcvRecord(
                trade_date=today,
                symbol=clean,
                quote_asset="USD",
                open_usd=1.0,
                high_usd=1.0,
                low_usd=1.0,
                close_usd=1.0,
                volume_base=0.0,
                volume_quote_usd=0.0,
                source="usd_stablecoin_peg",
            )
        ]

    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=15.0, headers={"User-Agent": "SwanGoMarketETL/1.0"})
    try:
        # 1. Primary: Binance dedicated public market endpoint (no API key)
        for attempt in range(2):
            resp = await http.get(
                BINANCE_PUBLIC_KLINES_URL,
                params={"symbol": f"{clean}USDT", "interval": "1d", "limit": min(1000, max(5, days))},
            )
            if resp.status_code == 429:
                await asyncio.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code == 200:
                parsed = parse_binance_klines(clean, resp.json())
                if parsed:
                    return parsed
            break

        # 2. Fallback: Coinbase Exchange public candles (granularity 86400s = 1d)
        cb_resp = await http.get(
            COINBASE_PUBLIC_CANDLES_URL.format(symbol=clean),
            params={"granularity": 86400},
        )
        if cb_resp.status_code == 200:
            return parse_coinbase_candles(clean, cb_resp.json())
        return []
    except Exception as exc:  # noqa: BLE001
        logger.warning("Crypto OHLCV fetch failed for %s: %s", clean, exc)
        return []
    finally:
        if owns_client:
            await http.aclose()


async def load_crypto_universe_to_duckdb(
    symbols: tuple[str, ...] = DEFAULT_CRYPTO_UNIVERSE,
    days: int = 30,
    write_disposition: str = "WRITE_APPEND",
    duckdb_path: Path | str | None = None,
    conn: Any | None = None,
) -> int:
    """Fetch public daily OHLCV across curated crypto symbols and load into local DuckDB `crypto_ohlcv`."""
    all_rows: list[dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=15.0, headers={"User-Agent": "SwanGoMarketETL/2.0"}) as client:
        for sym in symbols:
            recs = await fetch_crypto_daily_ohlcv(sym, days=days, client=client)
            all_rows.extend(r.to_bq_row() for r in recs)
            await asyncio.sleep(0.15)  # Gentle public rate-limit hygiene

    if not all_rows:
        return 0
    return load_rows_to_duckdb(
        "crypto_ohlcv",
        all_rows,
        write_disposition=write_disposition,
        duckdb_path=duckdb_path,
        conn=conn,
    )
