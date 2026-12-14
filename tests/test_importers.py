"""Tests for B3 Área do Investidor XLSX/CSV, Bank OFX/CSV, and SINACOR brokerage note importers."""

import io

from openpyxl import Workbook

from src.models.schemas import CashflowEntryIn, CashflowSummary, DataEngineeringPipelineRequest
from src.services.importers import (
    parse_b3_investor_movements_csv,
    parse_b3_investor_xlsx,
    parse_bank_ofx_or_csv,
    parse_sinacor_text_deterministic,
    run_data_engineering_pipeline,
)


def test_parse_b3_xlsx_and_csv():
    wb = Workbook()
    ws = wb.active
    ws.append(["Entrada/Saída", "Data", "Movimentação", "Produto", "Instituição", "Quantidade", "Preço unitário", "Valor da Operação"])
    ws.append(["Credito", "10/11/2026", "Transferência - Liquidação", "WEGE3 - WEG S.A.", "XP", 100, "54,20", "5.420,00"])
    ws.append(["Credito", "15/11/2026", "Rendimento", "HGLG11 - PATRIA LOG", "XP", 50, "1,10", "55,00"])
    buf = io.BytesIO()
    wb.save(buf)

    trades = parse_b3_investor_xlsx(buf.getvalue())
    assert len(trades) == 2
    assert trades[0].ticker == "WEGE3"
    assert trades[0].side == "BUY"
    assert trades[0].quantity == 100.0
    assert trades[0].unit_price_brl == 54.20
    assert trades[1].ticker == "HGLG11"
    assert trades[1].asset_class == "FII"
    assert trades[1].side == "DIVIDEND"

    csv_trades = parse_b3_investor_movements_csv(
        "Entrada/Saída;Data;Movimentação;Produto;Quantidade;Preço unitário\nDebito;12/11/2026;Venda;PETR4 - PETROBRAS;200;38,60"
    )
    assert len(csv_trades) == 1
    assert csv_trades[0].side == "SELL"
    assert csv_trades[0].ticker == "PETR4"


def test_parse_bank_ofx_and_sinacor_text():
    ofx_sample = """
    <OFX>
    <STMTTRN><TRNTYPE>CREDIT<DTPOSTED>20261105<TRNAMT>12500.00<MEMO>SALARIO EMPRESA</STMTTRN>
    <STMTTRN><TRNTYPE>DEBIT<DTPOSTED>20261108<TRNAMT>-3450.50<MEMO>ALUGUEL APTO</STMTTRN>
    </OFX>
    """
    entries = parse_bank_ofx_or_csv(ofx_sample)
    assert len(entries) == 2
    assert entries[0]["entry_type"] == "income"
    assert entries[0]["amount_brl"] == 12500.0
    assert entries[1]["entry_type"] == "expense"
    assert entries[1]["amount_brl"] == 3450.50

    sinacor_sample = """
    NOTA DE CORRETAGEM   Data pregão: 14/11/2026
    1-BOVESPA C VISTA WEGE3 ON NM 100 54,20 5.420,00 D
    1-BOVESPA V VISTA PETR4 PN N2 200 38,60 7.720,00 C
    """
    notes_trades = parse_sinacor_text_deterministic(sinacor_sample)
    assert len(notes_trades) == 2
    assert notes_trades[0].ticker == "WEGE3"
    assert notes_trades[0].side == "BUY"
    assert notes_trades[0].source_type == "nota_pdf"
    assert notes_trades[1].ticker == "PETR4"
    assert notes_trades[1].side == "SELL"
    assert notes_trades[1].source_type == "nota_pdf"


def test_bronze_silver_gold_data_engineering_pipeline():
    req = DataEngineeringPipelineRequest(
        entries=[
            CashflowEntryIn(
                entry_type="income",
                category="Renda",
                description="Salário Mensal",
                amount_brl=15000.0,
                is_essential=False,
                occurred_on="2026-11-05",
            ),
            CashflowEntryIn(
                entry_type="expense",
                category="Moradia",
                description="Condomínio",
                amount_brl=1200.0,
                is_essential=True,
                occurred_on="2026-11-10",
            ),
            # Duplicate of previous entry -> should be dropped in Silver
            CashflowEntryIn(
                entry_type="expense",
                category="Moradia",
                description="Condomínio",
                amount_brl=1200.0,
                is_essential=True,
                occurred_on="2026-11-10",
            ),
            CashflowEntryIn(
                entry_type="expense",
                category="Lazer",
                description="Restaurante",
                amount_brl=200.0,
                is_essential=False,
                occurred_on="2026-11-12",
            ),
            CashflowEntryIn(
                entry_type="expense",
                category="Lazer",
                description="Restaurante Fim de Semana",
                amount_brl=220.0,
                is_essential=False,
                occurred_on="2026-11-13",
            ),
            # Outlier anomaly + installment pattern 03/10
            CashflowEntryIn(
                entry_type="expense",
                category="Lazer",
                description="Viagem Internacional Parc 03/10",
                amount_brl=2400.0,
                is_essential=False,
                occurred_on="2026-11-14",
            ),
        ],
        cashflow=CashflowSummary(
            monthly_income_brl=15000.0,
            monthly_essential_expenses_brl=4500.0,
            monthly_lifestyle_expenses_brl=2500.0,
            monthly_investable_surplus_brl=8000.0,
            liquid_emergency_reserve_brl=35000.0,
            available_checking_cash_brl=6500.0,
            credit_card_limit_brl=18000.0,
            credit_card_used_brl=3600.0,
            monthly_existing_installments_brl=800.0,
        ),
    )

    out = run_data_engineering_pipeline(req)
    assert out.bronze["raw_records_count"] == 6
    assert len(out.bronze["source_checksum_sha256"]) == 64
    assert out.silver["valid_records_count"] == 5
    assert out.silver["deduplicated_dropped_count"] == 1
    assert out.silver["installments_detected_count"] == 1
    assert len(out.silver["anomalies"]) == 1
    assert len(out.gold["monthly_runway_12m"]) == 12
    assert out.gold["finance_traffic_light"] == "GREEN"

