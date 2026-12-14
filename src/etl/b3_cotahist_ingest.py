"""Official B3 COTAHIST 245-byte fixed-width market quote parser and nightly downloader."""

from __future__ import annotations

import io
import logging
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from src.etl.duckdb_loader import load_rows_to_duckdb
from src.models.schemas import AssetClass

logger = logging.getLogger("swango.etl.b3")

B3_COTAHIST_DAILY_URL = "https://bvmf.bmfbovespa.com.br/InstDados/SerHist/COTAHIST_D{ddmmyyyy}.ZIP"
B3_COTAHIST_MONTHLY_URL = "https://bvmf.bmfbovespa.com.br/InstDados/SerHist/COTAHIST_M{mmyyyy}.ZIP"
B3_INDEX_SYMBOLS: dict[str, str] = {
    "IBOV": "^BVSP",
    "IFIX": "IFIX.SA",
    "IDIV": "IDIV.SA",
}

# Common B3 ETFs (11-suffix tickers that are ETFs rather than FIIs)
KNOWN_B3_ETFS = {
    "BOVA11",
    "SMAL11",
    "IVVB11",
    "HASH11",
    "NASD11",
    "SPXI11",
    "DIVO11",
    "IDIV11",
    "ECOO11",
    "FIND11",
    "MATB11",
    "IMAB11",
    "B5P211",
    "IRFM11",
    "LFTS11",
    "GOLD11",
    "XFIX11",
    "TECK11",
    "WRLD11",
}


@dataclass(slots=True)
class CotahistRecord:
    trade_date: date
    ticker: str
    asset_class: AssetClass
    bdi_code: str
    market_type: str
    company_short_name: str
    spec: str
    open_price: float
    high_price: float
    low_price: float
    average_price: float
    close_price: float
    volume_shares: int
    volume_financial_brl: float


def classify_b3_asset(ticker: str, bdi_code: str, spec: str = "") -> AssetClass:
    """Classify a B3 ticker into STOCK, FII, ETF, or BDR using official BDI/ticker conventions."""
    t = ticker.strip().upper()
    s = spec.strip().upper()
    bdi = bdi_code.strip()

    if bdi == "12" or "FII" in s or "FIAGRO" in s:
        return "FII"
    if t.endswith("34") or t.endswith("35") or t.endswith("32") or t.endswith("33") or "BDR" in s:
        return "BDR"
    if t in KNOWN_B3_ETFS or bdi == "14" or "ETF" in s:
        return "ETF"
    if t.endswith("11"):
        # Standard B3 convention: most *11 tickers outside ETFs & Units are FIIs
        if "UNT" in s or "UNIT" in s:
            return "STOCK"
        return "FII"
    return "STOCK"


def parse_cotahist_line(line: str) -> CotahistRecord | None:
    """Parse a single 245-character B3 COTAHIST detail record (`TIPREG == '01'`)."""
    if len(line) < 188 or not line.startswith("01"):
        return None

    market_type = line[24:27].strip()
    # Focus on Lote Padrão (010) and Fracionário if needed — 010 is canonical closing quote
    if market_type != "010":
        return None

    bdi_code = line[10:12].strip()
    # Accept Lote Padrão (02), FII (12), BDR/ETF/Outros (14, 96)
    if bdi_code not in {"02", "12", "14", "96"}:
        return None

    raw_date = line[2:10]
    try:
        trade_date = datetime.strptime(raw_date, "%Y%m%d").date()
    except ValueError:
        return None

    ticker = line[12:24].strip().upper()
    if not ticker:
        return None

    company_short_name = line[27:39].strip()
    spec = line[39:49].strip()

    def _price(start: int, end: int) -> float:
        raw = line[start:end].strip()
        return round(int(raw) / 100.0, 2) if raw.isdigit() else 0.0

    def _int(start: int, end: int) -> int:
        raw = line[start:end].strip()
        return int(raw) if raw.isdigit() else 0

    open_price = _price(56, 69)
    high_price = _price(69, 82)
    low_price = _price(82, 95)
    average_price = _price(95, 108)
    close_price = _price(108, 121)
    volume_shares = _int(152, 170)
    volume_financial_brl = _price(170, 188)

    if close_price <= 0:
        return None

    return CotahistRecord(
        trade_date=trade_date,
        ticker=ticker,
        asset_class=classify_b3_asset(ticker, bdi_code, spec),
        bdi_code=bdi_code,
        market_type=market_type,
        company_short_name=company_short_name,
        spec=spec,
        open_price=open_price,
        high_price=high_price,
        low_price=low_price,
        average_price=average_price,
        close_price=close_price,
        volume_shares=volume_shares,
        volume_financial_brl=volume_financial_brl,
    )


def parse_cotahist_text(lines: Iterable[str], tickers_filter: set[str] | None = None) -> list[CotahistRecord]:
    """Parse an entire COTAHIST stream into typed `CotahistRecord` rows."""
    records: list[CotahistRecord] = []
    normalized_filter = {t.upper() for t in tickers_filter} if tickers_filter else None

    for raw_line in lines:
        rec = parse_cotahist_line(raw_line.rstrip("\r\n"))
        if rec is None:
            continue
        if normalized_filter and rec.ticker not in normalized_filter:
            continue
        records.append(rec)

    return records


async def fetch_cotahist_daily(target_date: date, tickers_filter: set[str] | None = None) -> list[CotahistRecord]:
    """Download and parse official daily B3 COTAHIST ZIP archive (zero token cost)."""
    url = B3_COTAHIST_DAILY_URL.format(ddmmyyyy=target_date.strftime("%d%m%Y"))
    async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
        resp = await client.get(url)
        resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        txt_names = [n for n in zf.namelist() if n.upper().endswith(".TXT")]
        if not txt_names:
            return []
        with zf.open(txt_names[0]) as fh:
            text_stream = io.TextIOWrapper(fh, encoding="latin-1")
            return parse_cotahist_text(text_stream, tickers_filter=tickers_filter)


def cotahist_record_to_bq_row(rec: CotahistRecord) -> dict[str, Any]:
    """Serialize a parsed `CotahistRecord` to BigQuery `cotahist_daily` Bronze schema."""
    return {
        "trade_date": rec.trade_date.isoformat(),
        "ticker": rec.ticker,
        "asset_class": rec.asset_class,
        "bdi_code": rec.bdi_code,
        "company_short_name": rec.company_short_name,
        "spec": rec.spec,
        "open_price": rec.open_price,
        "high_price": rec.high_price,
        "low_price": rec.low_price,
        "average_price": rec.average_price,
        "close_price": rec.close_price,
        "volume_shares": rec.volume_shares,
        "volume_financial_brl": rec.volume_financial_brl,
    }


async def fetch_cotahist_monthly(year: int, month: int, tickers_filter: set[str] | None = None) -> list[CotahistRecord]:
    """Download and parse official monthly B3 COTAHIST ZIP archive (`COTAHIST_M{mmyyyy}.ZIP`)."""
    url = B3_COTAHIST_MONTHLY_URL.format(mmyyyy=f"{month:02d}{year:04d}")
    async with httpx.AsyncClient(timeout=90.0, follow_redirects=True) as client:
        resp = await client.get(url)
        if resp.status_code != 200:
            return []

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        txt_names = [n for n in zf.namelist() if n.upper().endswith(".TXT")]
        if not txt_names:
            return []
        with zf.open(txt_names[0]) as fh:
            text_stream = io.TextIOWrapper(fh, encoding="latin-1")
            return parse_cotahist_text(text_stream, tickers_filter=tickers_filter)


async def load_cotahist_to_duckdb(
    target_date: date,
    *,
    tickers_filter: set[str] | None = None,
    duckdb_path: Path | str | None = None,
    conn: Any | None = None,
) -> int:
    """Download official daily B3 COTAHIST ZIP (with 3-day holiday fallback) and load into local DuckDB."""
    records: list[CotahistRecord] = []
    used_date = target_date
    for offset in range(4):
        cand = target_date - timedelta(days=offset)
        try:
            records = await fetch_cotahist_daily(cand, tickers_filter=tickers_filter)
            if records:
                used_date = cand
                break
        except Exception:  # noqa: BLE001
            continue
    rows = [cotahist_record_to_bq_row(r) for r in records]
    return load_rows_to_duckdb(
        "cotahist_daily",
        rows,
        partition_date=used_date,
        write_disposition="WRITE_TRUNCATE",
        duckdb_path=duckdb_path,
        conn=conn,
    )


async def load_cotahist_recent_months_to_duckdb(
    target_date: date,
    *,
    months: int = 4,
    duckdb_path: Path | str | None = None,
    conn: Any | None = None,
) -> int:
    """Bootstrap recent months of B3 COTAHIST (~80+ trading days) + latest daily sessions into local DuckDB."""
    rows: list[dict[str, Any]] = []
    seen_dates: set[str] = set()

    year, month = target_date.year, target_date.month
    for idx in range(months):
        m = month - idx
        y = year
        while m <= 0:
            m += 12
            y -= 1
        try:
            recs = await fetch_cotahist_monthly(y, m)
            for r in recs:
                iso = r.trade_date.isoformat()
                seen_dates.add(iso)
                rows.append(cotahist_record_to_bq_row(r))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Monthly COTAHIST %02d/%04d skipped: %s", m, y, exc)

    # Supplement current incomplete month with daily ZIPs not yet in monthly archive
    for offset in range(21):
        cand = target_date - timedelta(days=offset)
        if cand.weekday() >= 5 or cand.isoformat() in seen_dates:
            continue
        try:
            recs = await fetch_cotahist_daily(cand)
            for r in recs:
                rows.append(cotahist_record_to_bq_row(r))
        except Exception:  # noqa: BLE001
            continue

    if not rows:
        return 0
    return load_rows_to_duckdb(
        "cotahist_daily",
        rows,
        partition_date=None,
        write_disposition="WRITE_TRUNCATE",
        duckdb_path=duckdb_path,
        conn=conn,
    )


async def load_b3_indices_to_duckdb(
    *,
    duckdb_path: Path | str | None = None,
    conn: Any | None = None,
) -> int:
    """Ingest daily IBOV / IFIX / IDIV benchmark levels into local DuckDB `b3_index_daily`."""
    rows: list[dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=15.0, headers={"User-Agent": "SwanGoMarketETL/2.0"}) as client:
        for index_code, yahoo_sym in B3_INDEX_SYMBOLS.items():
            try:
                resp = await client.get(
                    f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_sym}?range=1y&interval=1d"
                )
                if resp.status_code != 200:
                    continue
                payload = resp.json()
                result = (((payload.get("chart") or {}).get("result")) or [None])[0]
                if not result:
                    continue
                timestamps = result.get("timestamp") or []
                closes = (((result.get("indicators") or {}).get("quote")) or [{}])[0].get("close") or []
                prev_c: float | None = None
                for ts, close in zip(timestamps, closes, strict=False):
                    if not isinstance(close, (int, float)) or close <= 0:
                        continue
                    dt = datetime.fromtimestamp(float(ts), tz=UTC).date()
                    ret = round(((close - prev_c) / prev_c) * 100.0, 4) if prev_c and prev_c > 0 else None
                    prev_c = float(close)
                    rows.append(
                        {
                            "trade_date": dt.isoformat(),
                            "index_code": index_code,
                            "close_points": round(float(close), 4),
                            "daily_return_pct": ret,
                            "source": "b3_index_feed",
                        }
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Index fetch skipped for %s: %s", index_code, exc)
    if not rows:
        return 0
    return load_rows_to_duckdb(
        "b3_index_daily",
        rows,
        write_disposition="WRITE_TRUNCATE",
        duckdb_path=duckdb_path,
        conn=conn,
    )
