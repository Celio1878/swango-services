"""Official Banco Central do Brasil (BCB SGS API) & Tesouro Transparente benchmark fetcher and BigQuery loader."""

from __future__ import annotations

import csv
import io
import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from src.etl.duckdb_loader import load_rows_to_duckdb
from src.models.schemas import MacroBenchmarks

logger = logging.getLogger("swango.etl.bcb")

BCB_SGS_RANGE_URL = (
    "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{series_id}/dados"
    "?formato=json&dataInicial={start_br}&dataFinal={end_br}"
)
TESOURO_TRANSPARENTE_CSV_URL = (
    "https://www.tesourotransparente.gov.br/ckan/dataset/"
    "df56aa42-484a-4a59-8184-7676580c81e3/resource/"
    "796d2059-14e9-44e3-80c9-2d9e30b405c1/download/PrecoTaxaTesouroDireto.csv"
)

BCB_SERIES = {
    "selic": 432,        # Meta Selic definida pelo Copom (% a.a.)
    "cdi_daily": 4389,   # CDI acumulado anualizado (% a.a.)
    "ipca_monthly": 433, # IPCA variação mensal (%)
    "ptax_usd": 1,       # Dólar PTAX venda (BRL)
}


def parse_bcb_latest(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    raw = str(rows[-1].get("valor", "0")).replace(",", ".")
    try:
        return float(raw)
    except ValueError:
        return 0.0


def compound_ipca_12m(rows: list[dict]) -> float:
    """Compound last 12 monthly IPCA percentages into annual 12-month IPCA."""
    if not rows:
        return 0.0
    acc = 1.0
    for row in rows[-12:]:
        try:
            monthly_pct = float(str(row.get("valor", "0")).replace(",", "."))
            acc *= 1.0 + (monthly_pct / 100.0)
        except ValueError:
            continue
    return round((acc - 1.0) * 100.0, 2)


def _parse_br_date_iso(raw: str) -> str | None:
    text = (raw or "").strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text[:10], fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _parse_br_float(raw: str) -> float:
    cleaned = (raw or "0").strip().replace(".", "").replace(",", ".")
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def parse_tesouro_direto_csv(csv_text: str, limit_recent_rows: int = 500) -> list[dict[str, Any]]:
    """Parse official Tesouro Transparente `PrecoTaxaTesouroDireto.csv` into BigQuery Bronze rows."""
    reader = csv.DictReader(io.StringIO(csv_text), delimiter=";")
    parsed: list[dict[str, Any]] = []
    for row in reader:
        bond_type = (row.get("Tipo Titulo") or "").strip()
        ref_date = _parse_br_date_iso(row.get("Data Base") or "")
        maturity = _parse_br_date_iso(row.get("Data Vencimento") or "")
        if not bond_type or not ref_date or not maturity:
            continue
        buy_rate = _parse_br_float(row.get("Taxa Compra Manha") or "0")
        sell_rate = _parse_br_float(row.get("Taxa Venda Manha") or "0")
        unit_price = _parse_br_float(row.get("PU Base Manha") or row.get("PU Compra Manha") or "0")
        parsed.append(
            {
                "ref_date": ref_date,
                "bond_type": bond_type,
                "maturity_date": maturity,
                "buy_rate_pct": round(buy_rate, 4),
                "sell_rate_pct": round(sell_rate, 4),
                "unit_price_brl": round(unit_price, 4),
                "source": "tesouro_transparente",
            }
        )
    parsed.sort(key=lambda r: r["ref_date"], reverse=True)
    return parsed[:limit_recent_rows]


def extract_latest_tesouro_ipca_real_rate(rows: list[dict[str, Any]]) -> float:
    """Return latest real yield (% + IPCA) for long-duration Tesouro IPCA+ benchmark."""
    ipca_rows = [r for r in rows if "IPCA" in str(r.get("bond_type", "")).upper() and float(r.get("sell_rate_pct", 0)) > 0]
    if not ipca_rows:
        return 0.0
    latest_date = max(r["ref_date"] for r in ipca_rows)
    same_day = [r for r in ipca_rows if r["ref_date"] == latest_date]
    prefer_2035 = [r for r in same_day if str(r.get("maturity_date", "")).startswith(("2035", "2040", "2045"))]
    chosen = prefer_2035 or same_day
    return round(sum(float(r["sell_rate_pct"]) for r in chosen) / len(chosen), 2)


async def fetch_tesouro_yield_rows(limit_recent_rows: int = 500) -> list[dict[str, Any]]:
    """Fetch official Tesouro Direto daily yields CSV from Tesouro Transparente ($0.00)."""
    try:
        async with httpx.AsyncClient(timeout=25.0, follow_redirects=True) as client:
            resp = await client.get(TESOURO_TRANSPARENTE_CSV_URL)
            if resp.status_code != 200:
                return []
            return parse_tesouro_direto_csv(resp.content.decode("latin-1", errors="replace"), limit_recent_rows=limit_recent_rows)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Tesouro Transparente fetch failed: %s", exc)
        return []


def _bcb_range_url(series_id: int, lookback_days: int) -> str:
    end_dt = date.today()
    start_dt = end_dt - timedelta(days=lookback_days)
    return BCB_SGS_RANGE_URL.format(
        series_id=series_id,
        start_br=start_dt.strftime("%d/%m/%Y"),
        end_br=end_dt.strftime("%d/%m/%Y"),
    )


async def fetch_bcb_macro_benchmarks() -> MacroBenchmarks:
    """Fetch official SELIC, CDI, 12m IPCA, PTAX USD/BRL, and Tesouro IPCA+ real yield."""
    headers = {"User-Agent": "SwanGoMarketETL/1.0", "Accept": "application/json"}
    async with httpx.AsyncClient(timeout=20.0, headers=headers) as client:
        selic_resp = await client.get(_bcb_range_url(BCB_SERIES["selic"], lookback_days=45))
        cdi_resp = await client.get(_bcb_range_url(BCB_SERIES["cdi_daily"], lookback_days=45))
        ipca_resp = await client.get(_bcb_range_url(BCB_SERIES["ipca_monthly"], lookback_days=420))
        ptax_resp = await client.get(_bcb_range_url(BCB_SERIES["ptax_usd"], lookback_days=45))

        selic_resp.raise_for_status()
        cdi_resp.raise_for_status()
        ipca_resp.raise_for_status()
        ptax_resp.raise_for_status()

    selic = parse_bcb_latest(selic_resp.json())
    cdi = parse_bcb_latest(cdi_resp.json())
    ipca_12m = compound_ipca_12m(ipca_resp.json())
    ptax = parse_bcb_latest(ptax_resp.json())

    tesouro_rows = await fetch_tesouro_yield_rows(limit_recent_rows=120)
    tesouro_ipca_rate = extract_latest_tesouro_ipca_real_rate(tesouro_rows)

    return MacroBenchmarks(
        selic_annual_pct=round(selic, 2),
        cdi_annual_pct=round(cdi, 2),
        ipca_12m_pct=ipca_12m,
        ptax_usd_brl=round(ptax, 4),
        tesouro_ipca_2035_real_pct=tesouro_ipca_rate,
        ibov_12m_change_pct=0.0,
        source="bcb_sgs_live",
        updated_at=datetime.now(UTC).isoformat(),
    )


async def load_bcb_and_tesouro_to_duckdb(
    *,
    duckdb_path: Path | str | None = None,
    conn: Any | None = None,
) -> int:
    """Load recent BCB SGS macro series & Tesouro Transparente daily yields into local DuckDB Bronze."""
    macro_rows: list[dict[str, Any]] = []
    headers = {"User-Agent": "SwanGoMarketETL/2.0", "Accept": "application/json"}
    async with httpx.AsyncClient(timeout=25.0, headers=headers) as client:
        for _name, series_id in BCB_SERIES.items():
            lookback_days = 450
            resp = await client.get(_bcb_range_url(series_id, lookback_days=lookback_days))
            if resp.status_code != 200:
                logger.warning("BCB SGS series %s returned HTTP %s", series_id, resp.status_code)
                continue
            for item in resp.json():
                iso_dt = _parse_br_date_iso(str(item.get("data") or ""))
                if not iso_dt:
                    continue
                try:
                    val = float(str(item.get("valor") or "0").replace(",", "."))
                except ValueError:
                    continue
                macro_rows.append(
                    {
                        "ref_date": iso_dt,
                        "series_code": str(series_id),
                        "value": round(val, 6),
                        "source": "bcb_sgs",
                    }
                )

    loaded = 0
    if macro_rows:
        loaded += load_rows_to_duckdb(
            "macro_series", macro_rows, write_disposition="WRITE_TRUNCATE", duckdb_path=duckdb_path, conn=conn
        )

    tesouro_rows = await fetch_tesouro_yield_rows(limit_recent_rows=500)
    if tesouro_rows:
        loaded += load_rows_to_duckdb(
            "tesouro_yields", tesouro_rows, write_disposition="WRITE_TRUNCATE", duckdb_path=duckdb_path, conn=conn
        )
    return loaded
