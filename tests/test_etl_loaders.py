"""Tests for embedded DuckDB Bronze loader, dbt-duckdb 49-test build, Crypto/SEC/CVM/Tesouro parsers, and publish-gated SQLite WAL hot-cache sync."""

from datetime import UTC, date, datetime

import pytest
from sqlmodel import Session, create_engine

from src.core.db import init_db
from src.db.models import AssetCacheRow, MacroBenchmarkRow, PipelineHealthRow
from src.etl.b3_cotahist_ingest import CotahistRecord, cotahist_record_to_bq_row
from src.etl.bcb_macro_ingest import extract_latest_tesouro_ipca_real_rate, parse_tesouro_direto_csv
from src.etl.crypto_spot_ingest import parse_binance_klines, parse_coinbase_candles
from src.etl.cvm_open_data_ingest import (
    extract_raw_cvm_statement_rows,
    parse_cvm_cad_cia_csv,
    parse_cvm_fii_monthly_csv,
)
from src.etl.duckdb_loader import BRONZE_SCHEMA, load_rows_to_duckdb, open_duckdb_connection
from src.etl.pipeline import run_dbt_build_and_freshness
from src.etl.sec_edgar_ingest import parse_sec_company_facts
from src.etl.sqlite_hot_cache_sync import build_sqlite_asset_cache_row, sync_gold_marts_to_sqlite


def test_duckdb_idempotent_bronze_loader_and_partition_replace(tmp_path):
    db_path = tmp_path / "market.duckdb"
    rec1 = CotahistRecord(
        trade_date=date(2026, 12, 10),
        ticker="WEGE3",
        asset_class="STOCK",
        bdi_code="02",
        market_type="010",
        company_short_name="WEG",
        spec="ON NM",
        open_price=53.5,
        high_price=54.8,
        low_price=53.2,
        average_price=54.1,
        close_price=54.2,
        volume_shares=1000000,
        volume_financial_brl=54100000.0,
    )
    rec2 = CotahistRecord(
        trade_date=date(2026, 12, 11),
        ticker="WEGE3",
        asset_class="STOCK",
        bdi_code="02",
        market_type="010",
        company_short_name="WEG",
        spec="ON NM",
        open_price=54.2,
        high_price=55.0,
        low_price=54.0,
        average_price=54.5,
        close_price=54.9,
        volume_shares=1200000,
        volume_financial_brl=65400000.0,
    )

    assert load_rows_to_duckdb("cotahist_daily", [cotahist_record_to_bq_row(rec1)], partition_date=date(2026, 12, 10), duckdb_path=db_path) == 1
    assert load_rows_to_duckdb("cotahist_daily", [cotahist_record_to_bq_row(rec2)], partition_date=date(2026, 12, 11), duckdb_path=db_path) == 1
    # Replacing Dec 10 partition keeps Dec 11 intact and preserves zero-padded bdi_code='02' as VARCHAR
    assert load_rows_to_duckdb("cotahist_daily", [cotahist_record_to_bq_row(rec1)], partition_date=date(2026, 12, 10), duckdb_path=db_path) == 1

    conn = open_duckdb_connection(db_path, read_only=True)
    try:
        rows = conn.execute(f"SELECT trade_date, ticker, bdi_code FROM {BRONZE_SCHEMA}.cotahist_daily ORDER BY trade_date").fetchall()
        assert len(rows) == 2
        assert rows[0][2] == "02"
    finally:
        conn.close()


def test_parse_crypto_binance_and_coinbase_feeds():
    binance_payload = [
        [1763337600000, "91000.0", "93500.0", "90200.0", "92800.5", "12450.5", 1763423999999, "1150000000.0"],
    ]
    b_recs = parse_binance_klines("btc", binance_payload)
    assert len(b_recs) == 1
    assert b_recs[0].symbol == "BTC"
    assert b_recs[0].close_usd == 92800.5
    assert b_recs[0].source == "binance_public_vision"

    coinbase_payload = [
        [1763337600, 3100.0, 3290.0, 3150.0, 3250.25, 42000.0],
    ]
    c_recs = parse_coinbase_candles("eth", coinbase_payload)
    assert len(c_recs) == 1
    assert c_recs[0].symbol == "ETH"
    assert c_recs[0].close_usd == 3250.25
    assert c_recs[0].source == "coinbase_public_exchange"


def test_parse_sec_edgar_company_facts():
    payload = {
        "cik": 320193,
        "entityName": "Apple Inc.",
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "fy": 2025, "fp": "FY", "filed": "2025-11-01", "end": "2025-09-27", "val": 395000000000},
                            {"form": "10-K", "fy": 2019, "fp": "FY", "filed": "2019-10-31", "end": "2019-09-28", "val": 260000000000},
                        ]
                    }
                },
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "fy": 2025, "fp": "FY", "filed": "2025-11-01", "end": "2025-09-27", "val": 98000000000},
                        ]
                    }
                },
            }
        },
    }
    rows = parse_sec_company_facts(payload, us_ticker="AAPL", bdr_ticker="AAPL34", min_fiscal_year=2022)
    assert len(rows) == 2
    assert rows[0].cik == "0000320193"
    assert rows[0].bdr_ticker == "AAPL34"
    assert {r.concept for r in rows} == {"Revenues", "NetIncomeLoss"}


def test_parse_tesouro_and_cvm_cadastro_and_fii_csv():
    tesouro_csv = "\n".join(
        [
            "Tipo Titulo;Data Vencimento;Data Base;Taxa Compra Manha;Taxa Venda Manha;PU Compra Manha;PU Venda Manha;PU Base Manha",
            "Tesouro IPCA+;15/05/2035;17/11/2026;6,62;6,74;2145,50;2120,10;2118,00",
            "Tesouro Selic;01/03/2029;17/11/2026;0,12;0,13;15400,00;15398,00;15395,00",
        ]
    )
    t_rows = parse_tesouro_direto_csv(tesouro_csv)
    assert len(t_rows) == 2
    assert extract_latest_tesouro_ipca_real_rate(t_rows) == 6.74

    cad_csv = "\n".join(
        [
            "CNPJ_CIA;DENOM_SOCIAL;CD_CVM;SIT;SETOR_ATIV;TP_MERC",
            "84.429.695/0001-11;WEG S.A.;5410;ATIVO;Máquinas e Equipamentos;BOLSA",
            "00.000.000/0001-00;CANCELADA SA;9999;CANCELADA;Outros;BOLSA",
        ]
    )
    cad_rows = parse_cvm_cad_cia_csv(cad_csv)
    assert len(cad_rows) == 1
    assert cad_rows[0]["ticker_primary"] == "WEGE3"

    stmt_csv = "\n".join(
        [
            "CNPJ_CIA;DT_REFER;DT_INI_EXERC;VERSAO;CD_CVM;ESCALA_MOEDA;ORDEM_EXERC;CD_CONTA;DS_CONTA;VL_CONTA",
            "84.429.695/0001-11;2025-12-31;2025-01-01;2;5410;MIL;ÚLTIMO;3.01;Receita;38000000",
        ]
    )
    raw_stmts = extract_raw_cvm_statement_rows(stmt_csv, filing_type="DFP", statement_type="DRE", source_zip_url="https://dados.cvm.gov.br/")
    assert len(raw_stmts) == 1
    assert raw_stmts[0]["amount_brl"] == 38_000_000_000.0

    itr_dre_csv = "\n".join(
        [
            "CNPJ_CIA;DT_REFER;DT_INI_EXERC;VERSAO;CD_CVM;ESCALA_MOEDA;ORDEM_EXERC;CD_CONTA;DS_CONTA;VL_CONTA",
            "33.000.167/0001-01;2026-09-30;2026-07-01;1;9512;MIL;ÚLTIMO;3.01;Receita;120000000",
            "33.000.167/0001-01;2026-09-30;2026-01-01;1;9512;MIL;ÚLTIMO;3.01;Receita;360000000",
        ]
    )
    itr_stmts = extract_raw_cvm_statement_rows(itr_dre_csv, filing_type="ITR", statement_type="DRE", source_zip_url="https://dados.cvm.gov.br/")
    assert len(itr_stmts) == 1
    assert itr_stmts[0]["amount_brl"] == 360_000_000_000.0

    fii_comp = "\n".join(
        [
            "CNPJ_Fundo;Data_Referencia;Versao;Patrimonio_Liquido;Numero_Cotas;Valor_Patrimonial_Cotas;Rendimento_Distribuido_Cota;Percentual_Vacancia_Fisica",
            "11.728.688/0001-47;2026-10-31;1;5000000000;31250000;160,00;1,10;3,4",
        ]
    )
    fii_rows = parse_cvm_fii_monthly_csv(fii_comp)
    assert len(fii_rows) == 1
    assert fii_rows[0]["nav_per_share_brl"] == 160.0
    assert fii_rows[0]["vacancy_rate_pct"] == 3.4

    fii_geral_175 = "\n".join(
        [
            "CNPJ_Fundo_Classe;Nome_Fundo_Classe;Codigo_ISIN;Segmento_Atuacao",
            "00.332.266/0001-31;VIA PARQUE SHOPPING FII;BRFVPQCTF015;Shoppings",
        ]
    )
    fii_comp_175 = "\n".join(
        [
            "CNPJ_Fundo_Classe;Data_Referencia;Versao;Patrimonio_Liquido;Cotas_Emitidas;Valor_Patrimonial_Cotas;Percentual_Dividend_Yield_Mes",
            "00.332.266/0001-31;2026-01-01;2;258202136.67;2800149;92.2101;0.004342",
        ]
    )
    fii_175_rows = parse_cvm_fii_monthly_csv(fii_comp_175, fii_geral_175)
    assert len(fii_175_rows) == 1
    assert fii_175_rows[0]["ticker"] == "FVPQ11"
    assert fii_175_rows[0]["segment"] == "Shoppings"
    assert round(fii_175_rows[0]["monthly_dividend_per_share_brl"], 4) == round(92.2101 * 0.004342, 4)


def test_dbt_duckdb_build_and_publish_gated_sqlite_sync(tmp_path):
    with pytest.raises(RuntimeError, match="Publish gate blocked"):
        sync_gold_marts_to_sqlite(dbt_tests_passed=47, dbt_tests_failed=2)

    duck_path = tmp_path / "swango.duckdb"
    sqlite_engine = create_engine(f"sqlite:///{tmp_path / 'swango.db'}", connect_args={"check_same_thread": False})
    init_db(sqlite_engine)
    now = datetime.now(UTC).isoformat()

    conn = open_duckdb_connection(duck_path)
    load_rows_to_duckdb("cotahist_daily", [
        {"trade_date": "2026-12-10", "ticker": "WEGE3", "asset_class": "STOCK", "bdi_code": "02", "company_short_name": "WEG ON", "spec": "ON NM", "open_price": 52.0, "high_price": 54.0, "low_price": 51.5, "average_price": 53.0, "close_price": 53.5, "volume_shares": 100000, "volume_financial_brl": 5350000.0, "ingested_at": now},
        {"trade_date": "2026-12-11", "ticker": "WEGE3", "asset_class": "STOCK", "bdi_code": "02", "company_short_name": "WEG ON", "spec": "ON NM", "open_price": 53.5, "high_price": 55.0, "low_price": 53.0, "average_price": 54.0, "close_price": 54.2, "volume_shares": 120000, "volume_financial_brl": 6504000.0, "ingested_at": now},
        {"trade_date": "2026-12-11", "ticker": "HGLG11", "asset_class": "FII", "bdi_code": "12", "company_short_name": "PATRIA LOG", "spec": "CI", "open_price": 155.0, "high_price": 157.0, "low_price": 154.0, "average_price": 156.0, "close_price": 156.5, "volume_shares": 50000, "volume_financial_brl": 7825000.0, "ingested_at": now},
    ], conn=conn)
    load_rows_to_duckdb("b3_index_daily", [
        {"trade_date": "2026-12-10", "index_code": "IBOV", "close_points": 128000.0, "daily_return_pct": 0.5, "source": "b3", "ingested_at": now},
        {"trade_date": "2026-12-11", "index_code": "IBOV", "close_points": 129100.0, "daily_return_pct": 0.86, "source": "b3", "ingested_at": now},
    ], conn=conn)
    load_rows_to_duckdb("cvm_cad_cia", [
        {"cvm_code": "005410", "cnpj": "84.429.695/0001-11", "company_name": "WEG S.A.", "ticker_root": "WEGE", "ticker_primary": "WEGE3", "sector": "Bens Industriais", "subsector": "Maquinas", "status": "ATIVO", "ingested_at": now},
    ], conn=conn)
    load_rows_to_duckdb("cvm_fundamentals", [
        {"reference_date": "2025-12-31", "cvm_code": "005410", "cnpj": "84.429.695/0001-11", "ticker": "WEGE3", "statement_type": "DRE", "filing_type": "DFP", "account_code": "3.01", "account_description": "Receita", "amount_brl": 38000000000.0, "version": 1, "source_zip_url": "cvm", "ingested_at": now},
        {"reference_date": "2025-12-31", "cvm_code": "005410", "cnpj": "84.429.695/0001-11", "ticker": "WEGE3", "statement_type": "DRE", "filing_type": "DFP", "account_code": "3.11", "account_description": "Lucro", "amount_brl": 6000000000.0, "version": 1, "source_zip_url": "cvm", "ingested_at": now},
        {"reference_date": "2025-12-31", "cvm_code": "005410", "cnpj": "84.429.695/0001-11", "ticker": "WEGE3", "statement_type": "BPP", "filing_type": "DFP", "account_code": "2.03", "account_description": "PL", "amount_brl": 20000000000.0, "version": 1, "source_zip_url": "cvm", "ingested_at": now},
        {"reference_date": "2025-12-31", "cvm_code": "005410", "cnpj": "84.429.695/0001-11", "ticker": "WEGE3", "statement_type": "BPA", "filing_type": "DFP", "account_code": "1", "account_description": "Ativo", "amount_brl": 30000000000.0, "version": 1, "source_zip_url": "cvm", "ingested_at": now},
        {"reference_date": "2025-12-31", "cvm_code": "005410", "cnpj": "84.429.695/0001-11", "ticker": "WEGE3", "statement_type": "BPP", "filing_type": "DFP", "account_code": "2", "account_description": "Passivo+PL", "amount_brl": 30000000000.0, "version": 1, "source_zip_url": "cvm", "ingested_at": now},
    ], conn=conn)
    load_rows_to_duckdb("cvm_fii_monthly", [
        {"reference_date": "2026-11-30", "cnpj": "11.728.688/0001-47", "ticker": "HGLG11", "fund_name": "Patria Log FII", "segment": "Logistica", "patrimony_brl": 5000000000.0, "shares_count": 31250000.0, "nav_per_share_brl": 160.0, "monthly_dividend_per_share_brl": 1.1, "vacancy_rate_pct": 3.5, "version": 1, "ingested_at": now},
    ], conn=conn)
    load_rows_to_duckdb("macro_series", [
        {"ref_date": "2026-12-11", "series_code": "432", "value": 12.25, "source": "bcb", "ingested_at": now},
        {"ref_date": "2026-12-11", "series_code": "4389", "value": 12.15, "source": "bcb", "ingested_at": now},
        {"ref_date": "2026-12-11", "series_code": "433", "value": 0.35, "source": "bcb", "ingested_at": now},
        {"ref_date": "2026-12-11", "series_code": "1", "value": 5.8, "source": "bcb", "ingested_at": now},
    ], conn=conn)
    load_rows_to_duckdb("tesouro_yields", [
        {"ref_date": "2026-12-11", "bond_type": "Tesouro IPCA+", "maturity_date": "2035-05-15", "buy_rate_pct": 6.45, "sell_rate_pct": 6.50, "unit_price_brl": 2400.0, "source": "tesouro", "ingested_at": now},
    ], conn=conn)
    load_rows_to_duckdb("crypto_ohlcv", [
        {"trade_date": "2026-12-11", "symbol": "BTC", "quote_asset": "USD", "open_usd": 95000.0, "high_usd": 97000.0, "low_usd": 94000.0, "close_usd": 96500.0, "volume_base": 100.0, "volume_quote_usd": 9650000.0, "source": "binance", "ingested_at": now},
    ], conn=conn)
    load_rows_to_duckdb("sec_edgar_facts", [
        {"filing_date": "2026-11-01", "period_end": "2026-09-30", "cik": "0000320193", "us_ticker": "AAPL", "bdr_ticker": "AAPL34", "company_name": "Apple Inc.", "form_type": "10-K", "taxonomy": "us-gaap", "concept": "Revenues", "unit": "USD", "value": 390000000000.0, "fiscal_year": 2026, "fiscal_period": "FY", "ingested_at": now},
    ], conn=conn)
    conn.close()

    dbt_res = run_dbt_build_and_freshness(duckdb_path=duck_path, target="local")
    assert dbt_res["returncode"] == 0
    assert dbt_res["tests_passed"] == 49
    assert dbt_res["tests_failed"] == 0
    assert all(v == "PASS" for v in dbt_res["freshness"].values())

    sync_res = sync_gold_marts_to_sqlite(
        dbt_tests_passed=dbt_res["tests_passed"],
        dbt_tests_failed=dbt_res["tests_failed"],
        freshness_summary=dbt_res["freshness"],
        duckdb_path=duck_path,
        sqlite_engine=sqlite_engine,
    )
    assert sync_res["synced_assets"] == 3
    assert sync_res["synced_macro"] is True

    with Session(sqlite_engine) as session:
        weg = session.get(AssetCacheRow, "WEGE3")
        assert weg is not None and weg.close_price_brl == 54.2
        assert "dbt-duckdb" in weg.provenance_json
        macro = session.get(MacroBenchmarkRow, "BR_MACRO")
        assert macro is not None and macro.selic_annual_pct == 12.25
        health = session.get(PipelineHealthRow, "swango_local_dbt")
        assert health is not None and health.tests_passed == 49 and health.assets_synced == 3

    row = build_sqlite_asset_cache_row({"ticker": "wege3", "close_price_brl": 54.2, "provenance_json": {"transform_engine": "dbt-duckdb"}})
    assert row.ticker == "WEGE3"
    assert "dbt-duckdb" in row.provenance_json
