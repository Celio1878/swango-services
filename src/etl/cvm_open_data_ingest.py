"""Official CVM Dados Abertos (DFP / ITR / FRE / FII) CSV parser and fundamental ratio calculator."""

from __future__ import annotations

import csv
import io
import logging
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from src.etl.duckdb_loader import load_rows_to_duckdb

logger = logging.getLogger("swango.etl.cvm")

CVM_DFP_ZIP_URL = "https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/DFP/DADOS/dfp_cia_aberta_{year}.zip"
CVM_ITR_ZIP_URL = "https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/ITR/DADOS/itr_cia_aberta_{year}.zip"
CVM_CAD_CIA_URL = "https://dados.cvm.gov.br/dados/CIA_ABERTA/CAD/DADOS/cad_cia_aberta.csv"
CVM_FII_INF_MENSAL_URL = "https://dados.cvm.gov.br/dados/FII/DOC/INF_MENSAL/DADOS/inf_mensal_fii_{year}.zip"

# Curated primary CVM code -> B3 ticker bridge for top liquid B3 issuers (supplements dynamic CVM registry)
KNOWN_CVM_TO_TICKER: dict[str, str] = {
    "005410": "WEGE3",
    "009512": "PETR4",
    "004170": "VALE3",
    "019348": "ITUB4",
    "000906": "BBDC4",
    "001023": "BBAS3",
    "023264": "ABEV3",
    "020958": "B3SA3",
    "014311": "ELET3",
    "024376": "EQTL3",
    "018660": "PRIO3",
    "024295": "RADL3",
    "019763": "RENT3",
    "021610": "SUZB3",
    "019801": "LREN3",
    "020575": "MGLU3",
    "018376": "TAEE11",
    "017329": "EGIE3",
    "021016": "SBSP3",
    "024600": "VIVT3",
}

TARGET_CVM_ACCOUNTS: set[str] = {"1", "2", "1.01.01", "2.01.04", "2.02.01", "2.03", "3.01", "3.05", "3.11"}

# Standard CVM CPC/IFRS account codes across Brazilian listed companies
CVM_ACCOUNT_REVENUE = "3.01"
CVM_ACCOUNT_EBIT = "3.05"
CVM_ACCOUNT_NET_INCOME = "3.11"
CVM_ACCOUNT_CASH = "1.01.01"
CVM_ACCOUNT_SHORT_DEBT = "2.01.04"
CVM_ACCOUNT_LONG_DEBT = "2.02.01"
CVM_ACCOUNT_EQUITY = "2.03"


@dataclass(slots=True)
class CvmNormalizedFundamentals:
    cvm_code: str
    cnpj: str
    company_name: str
    reference_date: str
    filing_type: str
    version: int
    revenue_brl: float
    ebit_brl: float
    net_income_brl: float
    cash_brl: float
    gross_debt_brl: float
    net_debt_brl: float
    shareholders_equity_brl: float
    roe_pct: float | None
    net_margin_pct: float | None
    net_debt_to_ebit_proxy: float | None


def _parse_cvm_float(raw: str, scale: str) -> float:
    cleaned = (raw or "0").strip().replace(",", ".")
    try:
        val = float(cleaned)
    except ValueError:
        return 0.0
    if scale.strip().upper() == "MIL":
        return val * 1_000.0
    return val


def parse_cvm_statement_csv(
    csv_text: str,
    filing_type: str = "DFP",
    target_cvm_codes: set[str] | None = None,
) -> dict[tuple[str, str], CvmNormalizedFundamentals]:
    """Parse CVM DFP/ITR CSV text (DRE/BPA/BPP combined or individual) keeping latest `ORDEM_EXERC == 'ÚLTIMO'` & highest `VERSAO`."""
    reader = csv.DictReader(io.StringIO(csv_text), delimiter=";")
    grouped: dict[tuple[str, str], dict] = {}

    for row in reader:
        cvm_code = (row.get("CD_CVM") or "").strip()
        if not cvm_code:
            continue
        if target_cvm_codes and cvm_code not in target_cvm_codes:
            continue

        ordem = (row.get("ORDEM_EXERC") or "").strip().upper()
        if ordem and ordem != "ÚLTIMO" and ordem != "ULTIMO":
            continue

        ref_date = (row.get("DT_REFER") or "").strip()
        try:
            version = int((row.get("VERSAO") or "1").strip())
        except ValueError:
            version = 1

        key = (cvm_code, ref_date)
        bucket = grouped.setdefault(
            key,
            {
                "cvm_code": cvm_code,
                "cnpj": (row.get("CNPJ_CIA") or "").strip(),
                "company_name": (row.get("DENOM_CIA") or "").strip(),
                "reference_date": ref_date,
                "version": version,
                "accounts": {},
            },
        )

        # Keep highest filing version if amended
        if version > bucket["version"]:
            bucket["version"] = version
            bucket["accounts"] = {}
        elif version < bucket["version"]:
            continue

        acct_code = (row.get("CD_CONTA") or "").strip()
        amount = _parse_cvm_float(row.get("VL_CONTA") or "0", row.get("ESCALA_MOEDA") or "UNIDADE")
        bucket["accounts"][acct_code] = amount

    results: dict[tuple[str, str], CvmNormalizedFundamentals] = {}
    for key, bucket in grouped.items():
        accts = bucket["accounts"]
        revenue = accts.get(CVM_ACCOUNT_REVENUE, 0.0)
        ebit = accts.get(CVM_ACCOUNT_EBIT, 0.0)
        net_income = accts.get(CVM_ACCOUNT_NET_INCOME, 0.0)
        cash = accts.get(CVM_ACCOUNT_CASH, 0.0)
        gross_debt = accts.get(CVM_ACCOUNT_SHORT_DEBT, 0.0) + accts.get(CVM_ACCOUNT_LONG_DEBT, 0.0)
        net_debt = gross_debt - cash
        equity = accts.get(CVM_ACCOUNT_EQUITY, 0.0)

        roe_pct = round((net_income / equity) * 100.0, 2) if equity > 0 else None
        net_margin_pct = round((net_income / revenue) * 100.0, 2) if revenue > 0 else None
        net_debt_to_ebit = round(net_debt / ebit, 2) if ebit > 0 else None

        results[key] = CvmNormalizedFundamentals(
            cvm_code=bucket["cvm_code"],
            cnpj=bucket["cnpj"],
            company_name=bucket["company_name"],
            reference_date=bucket["reference_date"],
            filing_type=filing_type,
            version=bucket["version"],
            revenue_brl=round(revenue, 2),
            ebit_brl=round(ebit, 2),
            net_income_brl=round(net_income, 2),
            cash_brl=round(cash, 2),
            gross_debt_brl=round(gross_debt, 2),
            net_debt_brl=round(net_debt, 2),
            shareholders_equity_brl=round(equity, 2),
            roe_pct=roe_pct,
            net_margin_pct=net_margin_pct,
            net_debt_to_ebit_proxy=net_debt_to_ebit,
        )

    return results


async def fetch_cvm_zip_csvs(year: int, filing_type: str = "DFP") -> dict[str, str]:
    """Download official CVM DFP or ITR ZIP archive for a year and return `{filename: csv_text}`."""
    template = CVM_DFP_ZIP_URL if filing_type.upper() == "DFP" else CVM_ITR_ZIP_URL
    url = template.format(year=year)
    async with httpx.AsyncClient(timeout=90.0, follow_redirects=True) as client:
        resp = await client.get(url)
        resp.raise_for_status()

    out: dict[str, str] = {}
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        for name in zf.namelist():
            if name.lower().endswith(".csv") and any(k in name.lower() for k in ("_dre_con_", "_bpa_con_", "_bpp_con_")):
                out[name] = zf.read(name).decode("latin-1", errors="replace")
    return out


def parse_cvm_cad_cia_csv(csv_text: str) -> list[dict[str, Any]]:
    """Parse official CVM `cad_cia_aberta.csv` registry into BigQuery `cvm_cad_cia` Bronze rows."""
    reader = csv.DictReader(io.StringIO(csv_text), delimiter=";")
    rows: list[dict[str, Any]] = []
    for row in reader:
        cvm_code = (row.get("CD_CVM") or "").strip().zfill(6)
        company_name = (row.get("DENOM_SOCIAL") or row.get("DENOM_COMERC") or "").strip()
        if not cvm_code or cvm_code == "000000" or not company_name:
            continue
        status = (row.get("SIT") or "ATIVO").strip().upper()
        if status == "CANCELADA":
            continue
        ticker_primary = KNOWN_CVM_TO_TICKER.get(cvm_code)
        rows.append(
            {
                "cvm_code": cvm_code,
                "cnpj": (row.get("CNPJ_CIA") or "").strip(),
                "company_name": company_name,
                "ticker_root": ticker_primary[:4] if ticker_primary else None,
                "ticker_primary": ticker_primary,
                "sector": (row.get("SETOR_ATIV") or "Outros").strip() or "Outros",
                "subsector": (row.get("TP_MERC") or "").strip(),
                "status": status,
            }
        )
    return rows


def extract_raw_cvm_statement_rows(
    csv_text: str,
    *,
    filing_type: str,
    statement_type: str,
    source_zip_url: str,
) -> list[dict[str, Any]]:
    """Extract target CPC/IFRS account rows for BigQuery Bronze (`cvm_fundamentals`).

    For CVM ITR DRE files, each quarter contains both standalone 3M (`DT_INI_EXERC` = quarter start)
    and YTD cumulative (`DT_INI_EXERC` = fiscal year start) rows. We keep the earliest `DT_INI_EXERC`
    (YTD cumulative) per `(cvm_code, reference_date, filing_type, account_code, version)` so dbt's
    `stg_cvm_statements` computes exact standalone quarters and rolling LTM metrics.
    """
    reader = csv.DictReader(io.StringIO(csv_text), delimiter=";")
    selected: dict[tuple[str, str, str, str, int], tuple[str, dict[str, Any]]] = {}
    for row in reader:
        ordem = (row.get("ORDEM_EXERC") or "").strip().upper()
        if ordem and ordem not in {"ÚLTIMO", "ULTIMO"}:
            continue
        acct = (row.get("CD_CONTA") or "").strip()
        if acct not in TARGET_CVM_ACCOUNTS:
            continue
        cvm_code = (row.get("CD_CVM") or "").strip().zfill(6)
        ref_date = (row.get("DT_REFER") or "").strip()
        if not cvm_code or len(ref_date) < 10:
            continue
        try:
            version = int((row.get("VERSAO") or "1").strip())
        except ValueError:
            version = 1
        dt_ini = (row.get("DT_INI_EXERC") or "9999-12-31").strip()[:10]
        amount = _parse_cvm_float(row.get("VL_CONTA") or "0", row.get("ESCALA_MOEDA") or "UNIDADE")
        key = (cvm_code, ref_date[:10], filing_type.upper(), acct, version)
        existing = selected.get(key)
        if existing is not None and dt_ini >= existing[0]:
            continue
        selected[key] = (
            dt_ini,
            {
                "reference_date": ref_date[:10],
                "cvm_code": cvm_code,
                "cnpj": (row.get("CNPJ_CIA") or "").strip(),
                "ticker": KNOWN_CVM_TO_TICKER.get(cvm_code),
                "statement_type": statement_type,
                "filing_type": filing_type.upper(),
                "account_code": acct,
                "account_description": (row.get("DS_CONTA") or acct).strip(),
                "amount_brl": round(amount, 2),
                "version": version,
                "source_zip_url": source_zip_url,
            },
        )
    return [entry[1] for entry in selected.values()]


def _derive_fii_ticker(raw_ticker: str, isin: str) -> str | None:
    clean_t = (raw_ticker or "").strip().upper()
    if clean_t and len(clean_t) <= 8:
        return clean_t
    clean_isin = (isin or "").strip().upper()
    if clean_isin.startswith("BR") and len(clean_isin) >= 6:
        root = clean_isin[2:6]
        if root.isalnum():
            return f"{root}11"
    return None


def parse_cvm_fii_monthly_csv(
    complemento_csv: str,
    geral_csv: str = "",
) -> list[dict[str, Any]]:
    """Parse CVM `inf_mensal_fii` complemento & geral CSVs (Res. 175 + legacy headers) into BigQuery `cvm_fii_monthly` Bronze rows."""
    meta_by_cnpj: dict[str, dict[str, str | None]] = {}
    if geral_csv:
        for row in csv.DictReader(io.StringIO(geral_csv), delimiter=";"):
            cnpj = (row.get("CNPJ_Fundo_Classe") or row.get("CNPJ_Fundo") or row.get("CNPJ_FUNDO") or "").strip()
            if cnpj:
                ticker = _derive_fii_ticker(row.get("Ticker") or "", row.get("Codigo_ISIN") or "")
                meta_by_cnpj[cnpj] = {
                    "fund_name": (
                        row.get("Nome_Fundo_Classe")
                        or row.get("Nome_Fundo")
                        or row.get("DENOM_SOCIAL")
                        or ""
                    ).strip(),
                    "segment": (row.get("Segmento_Atuacao") or "Fundos Imobiliários").strip() or "Fundos Imobiliários",
                    "ticker": ticker,
                }

    rows: list[dict[str, Any]] = []
    for row in csv.DictReader(io.StringIO(complemento_csv), delimiter=";"):
        cnpj = (row.get("CNPJ_Fundo_Classe") or row.get("CNPJ_Fundo") or row.get("CNPJ_FUNDO") or "").strip()
        ref_date = (row.get("Data_Referencia") or row.get("DT_REFER") or "").strip()
        if not cnpj or len(ref_date) < 10:
            continue
        patrimony = _parse_cvm_float(row.get("Patrimonio_Liquido") or "0", "UNIDADE")
        shares = _parse_cvm_float(row.get("Cotas_Emitidas") or row.get("Numero_Cotas") or "0", "UNIDADE")
        nav = _parse_cvm_float(row.get("Valor_Patrimonial_Cotas") or "0", "UNIDADE")
        if nav <= 0 and shares > 0 and patrimony > 0:
            nav = round(patrimony / shares, 4)

        raw_div_brl = row.get("Rendimento_Distribuido_Cota")
        if raw_div_brl and raw_div_brl.strip():
            div_per_share = _parse_cvm_float(raw_div_brl, "UNIDADE")
        else:
            dy_month_frac = _parse_cvm_float(row.get("Percentual_Dividend_Yield_Mes") or "0", "UNIDADE")
            # CVM Res. 175 reports monthly DY as a decimal fraction (e.g., 0.004342 = 0.4342%)
            div_per_share = round(nav * dy_month_frac, 6) if nav > 0 and 0 < dy_month_frac < 0.25 else 0.0

        vacancy = _parse_cvm_float(row.get("Percentual_Vacancia_Fisica") or "0", "UNIDADE")
        try:
            version = int((row.get("Versao") or "1").strip())
        except ValueError:
            version = 1
        meta = meta_by_cnpj.get(cnpj, {})
        rows.append(
            {
                "reference_date": ref_date[:10],
                "cnpj": cnpj,
                "ticker": meta.get("ticker") or None,
                "fund_name": str(meta.get("fund_name") or cnpj),
                "segment": str(meta.get("segment") or "Fundos Imobiliários"),
                "patrimony_brl": round(patrimony, 2),
                "shares_count": round(shares, 4),
                "nav_per_share_brl": round(nav, 4),
                "monthly_dividend_per_share_brl": round(div_per_share, 6),
                "vacancy_rate_pct": round(vacancy, 4),
                "version": version,
            }
        )
    return rows


async def load_cvm_open_data_to_duckdb(
    year: int,
    *,
    duckdb_path: Path | str | None = None,
    conn: Any | None = None,
) -> int:
    """Download CVM Cadastro, DFP/ITR statements, and FII monthly reports and load into local DuckDB Bronze."""
    total_loaded = 0
    async with httpx.AsyncClient(timeout=90.0, follow_redirects=True) as client:
        try:
            cad_resp = await client.get(CVM_CAD_CIA_URL)
            if cad_resp.status_code == 200:
                cad_rows = parse_cvm_cad_cia_csv(cad_resp.content.decode("latin-1", errors="replace"))
                total_loaded += load_rows_to_duckdb(
                    "cvm_cad_cia", cad_rows, write_disposition="WRITE_TRUNCATE", duckdb_path=duckdb_path, conn=conn
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("CVM cad_cia_aberta skipped: %s", exc)

        stmt_rows: list[dict[str, Any]] = []
        fetch_specs = [("DFP", year - 1), ("DFP", year), ("ITR", year - 1), ("ITR", year)]
        for filing_type, filing_year in fetch_specs:
            try:
                csvs = await fetch_cvm_zip_csvs(year=filing_year, filing_type=filing_type)
                url = (CVM_DFP_ZIP_URL if filing_type == "DFP" else CVM_ITR_ZIP_URL).format(year=filing_year)
                for fname, text in csvs.items():
                    low = fname.lower()
                    st_type = "DRE" if "_dre_" in low else ("BPA" if "_bpa_" in low else "BPP")
                    stmt_rows.extend(
                        extract_raw_cvm_statement_rows(
                            text, filing_type=filing_type, statement_type=st_type, source_zip_url=url
                        )
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("CVM %s %d skipped: %s", filing_type, filing_year, exc)

        if stmt_rows:
            total_loaded += load_rows_to_duckdb(
                "cvm_fundamentals", stmt_rows, write_disposition="WRITE_TRUNCATE", duckdb_path=duckdb_path, conn=conn
            )

        try:
            fii_resp = await client.get(CVM_FII_INF_MENSAL_URL.format(year=year))
            if fii_resp.status_code == 200:
                comp_csv = ""
                geral_csv = ""
                with zipfile.ZipFile(io.BytesIO(fii_resp.content)) as zf:
                    for name in zf.namelist():
                        low = name.lower()
                        if "complemento" in low and low.endswith(".csv"):
                            comp_csv = zf.read(name).decode("latin-1", errors="replace")
                        elif "geral" in low and low.endswith(".csv"):
                            geral_csv = zf.read(name).decode("latin-1", errors="replace")
                if comp_csv:
                    fii_rows = parse_cvm_fii_monthly_csv(comp_csv, geral_csv)
                    total_loaded += load_rows_to_duckdb(
                        "cvm_fii_monthly", fii_rows, write_disposition="WRITE_TRUNCATE", duckdb_path=duckdb_path, conn=conn
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning("CVM FII monthly %d skipped: %s", year, exc)

    return total_loaded
