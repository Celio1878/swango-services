"""Public-domain SEC EDGAR XBRL fundamentals ingestor ($0.00/mo, zero commercial redistribution fees)."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from src.etl.duckdb_loader import load_rows_to_duckdb

logger = logging.getLogger("swango.etl.sec_edgar")

SEC_COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SEC_USER_AGENT = "SwanGoResearch/1.0 (support@aldeon.app)"

# Curated mapping: US ticker -> (10-digit SEC CIK, B3 BDR ticker)
BDR_TO_SEC_CIK_MAP: dict[str, tuple[str, str]] = {
    "AAPL": ("0000320193", "AAPL34"),
    "MSFT": ("0000789019", "MSFT34"),
    "NVDA": ("0001045810", "NVDC34"),
    "AMZN": ("0001018724", "AMZO34"),
    "GOOGL": ("0001652044", "GOGL34"),
    "META": ("0001326801", "M1TA34"),
    "TSLA": ("0001318605", "TSLA34"),
    "BRK-B": ("0001067983", "BERK34"),
    "JPM": ("0000019617", "JPMC34"),
    "JNJ": ("0000200406", "JNJB34"),
    "V": ("0001403161", "VISA34"),
    "PG": ("0000080424", "PGCO34"),
    "KO": ("0000021344", "COCA34"),
    "DIS": ("0001744489", "DISB34"),
    "NFLX": ("0001065280", "NFLX34"),
    "AMD": ("0000002488", "A1MD34"),
    "INTC": ("0000050863", "ITLC34"),
    "WMT": ("0000104169", "WALM34"),
    "PEP": ("0000077476", "PEPB34"),
    "COST": ("0000909832", "COWC34"),
}

TARGET_US_GAAP_CONCEPTS: tuple[str, ...] = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "OperatingIncomeLoss",
    "NetIncomeLoss",
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    "CashAndCashEquivalentsAtCarryingValue",
    "LongTermDebt",
    "LongTermDebtNoncurrent",
    "CommonStockSharesOutstanding",
    "WeightedAverageNumberOfDilutedSharesOutstanding",
)


@dataclass(slots=True)
class SecEdgarFactRow:
    filing_date: date
    period_end: date
    cik: str
    us_ticker: str
    bdr_ticker: str | None
    company_name: str
    form_type: str
    taxonomy: str
    concept: str
    unit: str
    value: float
    fiscal_year: int | None
    fiscal_period: str | None

    def to_bq_row(self) -> dict[str, Any]:
        return {
            "filing_date": self.filing_date.isoformat(),
            "period_end": self.period_end.isoformat(),
            "cik": self.cik,
            "us_ticker": self.us_ticker,
            "bdr_ticker": self.bdr_ticker,
            "company_name": self.company_name,
            "form_type": self.form_type,
            "taxonomy": self.taxonomy,
            "concept": self.concept,
            "unit": self.unit,
            "value": round(self.value, 4),
            "fiscal_year": self.fiscal_year,
            "fiscal_period": self.fiscal_period,
        }


def parse_sec_company_facts(
    payload: dict[str, Any],
    us_ticker: str,
    bdr_ticker: str | None = None,
    min_fiscal_year: int = 2022,
) -> list[SecEdgarFactRow]:
    """Extract normalized 10-K/10-Q/20-F XBRL rows from SEC EDGAR `companyfacts` JSON."""
    cik = str(payload.get("cik") or "").strip().zfill(10)
    company_name = str(payload.get("entityName") or us_ticker).strip()
    facts_root = payload.get("facts") or {}
    us_gaap = facts_root.get("us-gaap") or facts_root.get("ifrs-full") or {}
    taxonomy = "us-gaap" if "us-gaap" in facts_root else "ifrs-full"

    rows: list[SecEdgarFactRow] = []
    for concept in TARGET_US_GAAP_CONCEPTS:
        concept_obj = us_gaap.get(concept)
        if not isinstance(concept_obj, dict):
            continue
        units_map = concept_obj.get("units") or {}
        for unit_name in ("USD", "shares"):
            observations = units_map.get(unit_name) or []
            for obs in observations:
                form = str(obs.get("form") or "").upper().strip()
                if form not in {"10-K", "10-Q", "20-F"}:
                    continue
                fy_raw = obs.get("fy")
                try:
                    fy = int(fy_raw) if fy_raw is not None else None
                except (TypeError, ValueError):
                    fy = None
                if fy is not None and fy < min_fiscal_year:
                    continue

                filed_raw = str(obs.get("filed") or "")
                end_raw = str(obs.get("end") or "")
                val_raw = obs.get("val")
                if not filed_raw or not end_raw or not isinstance(val_raw, (int, float)):
                    continue
                try:
                    filed_dt = date.fromisoformat(filed_raw[:10])
                    end_dt = date.fromisoformat(end_raw[:10])
                except ValueError:
                    continue

                rows.append(
                    SecEdgarFactRow(
                        filing_date=filed_dt,
                        period_end=end_dt,
                        cik=cik,
                        us_ticker=us_ticker.upper(),
                        bdr_ticker=bdr_ticker.upper() if bdr_ticker else None,
                        company_name=company_name,
                        form_type=form,
                        taxonomy=taxonomy,
                        concept=concept,
                        unit=unit_name,
                        value=float(val_raw),
                        fiscal_year=fy,
                        fiscal_period=str(obs.get("fp") or "").upper() or None,
                    )
                )
    return rows


async def fetch_sec_company_facts(
    us_ticker: str,
    cik: str,
    bdr_ticker: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> list[SecEdgarFactRow]:
    """Download public-domain XBRL companyfacts from `data.sec.gov` respecting <=8 req/sec."""
    padded_cik = cik.strip().zfill(10)
    url = SEC_COMPANY_FACTS_URL.format(cik=padded_cik)
    owns_client = client is None
    http = client or httpx.AsyncClient(
        timeout=25.0,
        headers={"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"},
    )
    try:
        resp = await http.get(url)
        if resp.status_code != 200:
            logger.warning("SEC EDGAR HTTP %d for %s (CIK %s)", resp.status_code, us_ticker, padded_cik)
            return []
        return parse_sec_company_facts(resp.json(), us_ticker=us_ticker, bdr_ticker=bdr_ticker)
    except Exception as exc:  # noqa: BLE001
        logger.warning("SEC EDGAR fetch failed for %s: %s", us_ticker, exc)
        return []
    finally:
        if owns_client:
            await http.aclose()


async def load_sec_edgar_to_duckdb(
    universe: dict[str, tuple[str, str]] | None = None,
    *,
    duckdb_path: Path | str | None = None,
    conn: Any | None = None,
) -> int:
    """Ingest curated SEC EDGAR fundamentals for B3 BDR parents & US equities into local DuckDB."""
    targets = universe or BDR_TO_SEC_CIK_MAP
    all_rows: list[dict[str, Any]] = []
    async with httpx.AsyncClient(
        timeout=25.0,
        headers={"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"},
    ) as client:
        for us_ticker, (cik, bdr_ticker) in targets.items():
            facts = await fetch_sec_company_facts(us_ticker, cik, bdr_ticker=bdr_ticker, client=client)
            all_rows.extend(f.to_bq_row() for f in facts)
            await asyncio.sleep(0.15)  # Strictly < 7 req/sec (SEC cap is 10 req/sec)

    if not all_rows:
        return 0
    return load_rows_to_duckdb(
        "sec_edgar_facts",
        all_rows,
        write_disposition="WRITE_TRUNCATE",
        duckdb_path=duckdb_path,
        conn=conn,
    )
