"""Tests for B3 COTAHIST fixed-width parser, CVM Dados Abertos CSV parser, and BCB macro compounding."""

from datetime import date

from src.etl.b3_cotahist_ingest import classify_b3_asset, parse_cotahist_line, parse_cotahist_text
from src.etl.bcb_macro_ingest import compound_ipca_12m
from src.etl.cvm_open_data_ingest import parse_cvm_statement_csv


def _make_cotahist_line(
    trade_date: str = "20261114",
    bdi: str = "02",
    ticker: str = "WEGE3",
    market: str = "010",
    company: str = "WEG",
    spec: str = "ON      NM",
    pre_open: int = 5380,
    pre_high: int = 5450,
    pre_low: int = 5350,
    pre_med: int = 5410,
    pre_close: int = 5420,
    qty: int = 1250000,
    vol: int = 6762500000,
) -> str:
    # Build exact 245-char B3 COTAHIST detail record
    buf = [" "] * 245
    buf[0:2] = list("01")
    buf[2:10] = list(trade_date)
    buf[10:12] = list(bdi.ljust(2))
    buf[12:24] = list(ticker.ljust(12))
    buf[24:27] = list(market.ljust(3))
    buf[27:39] = list(company.ljust(12)[:12])
    buf[39:49] = list(spec.ljust(10)[:10])
    buf[56:69] = list(f"{pre_open:013d}")
    buf[69:82] = list(f"{pre_high:013d}")
    buf[82:95] = list(f"{pre_low:013d}")
    buf[95:108] = list(f"{pre_med:013d}")
    buf[108:121] = list(f"{pre_close:013d}")
    buf[152:170] = list(f"{qty:018d}")
    buf[170:188] = list(f"{vol:018d}")
    return "".join(buf)


def test_parse_cotahist_line_and_asset_classification():
    stock_line = _make_cotahist_line(bdi="02", ticker="WEGE3", pre_close=5420)
    fii_line = _make_cotahist_line(bdi="12", ticker="HGLG11", company="PATRIA LOG", spec="CI", pre_close=15780)
    etf_line = _make_cotahist_line(bdi="14", ticker="BOVA11", company="ISHARES BOVA", spec="CI", pre_close=12840)
    bdr_line = _make_cotahist_line(bdi="96", ticker="NVDC34", company="NVIDIA", spec="DRN", pre_close=1985)
    header_line = "00COTAHIST.2026B3" + " " * 228

    records = parse_cotahist_text([header_line, stock_line, fii_line, etf_line, bdr_line])
    assert len(records) == 4
    by_ticker = {r.ticker: r for r in records}

    assert by_ticker["WEGE3"].asset_class == "STOCK"
    assert by_ticker["WEGE3"].close_price == 54.20
    assert by_ticker["WEGE3"].trade_date == date(2026, 11, 14)
    assert by_ticker["HGLG11"].asset_class == "FII"
    assert by_ticker["HGLG11"].close_price == 157.80
    assert by_ticker["BOVA11"].asset_class == "ETF"
    assert by_ticker["NVDC34"].asset_class == "BDR"
    assert parse_cotahist_line(header_line) is None
    assert classify_b3_asset("MXRF11", "12", "CI") == "FII"


def test_parse_cvm_statement_csv_prefers_latest_version_and_computes_ratios():
    csv_sample = "\n".join(
        [
            "CNPJ_CIA;DT_REFER;VERSAO;DENOM_CIA;CD_CVM;ESCALA_MOEDA;ORDEM_EXERC;CD_CONTA;DS_CONTA;VL_CONTA",
            "84.429.695/0001-11;2025-12-31;1;WEG S.A.;005410;MIL;ÚLTIMO;3.01;Receita;35000000",
            "84.429.695/0001-11;2025-12-31;2;WEG S.A.;005410;MIL;ÚLTIMO;3.01;Receita;38000000",
            "84.429.695/0001-11;2025-12-31;2;WEG S.A.;005410;MIL;ÚLTIMO;3.05;EBIT;8500000",
            "84.429.695/0001-11;2025-12-31;2;WEG S.A.;005410;MIL;ÚLTIMO;3.11;Lucro Liquido;6100000",
            "84.429.695/0001-11;2025-12-31;2;WEG S.A.;005410;MIL;ÚLTIMO;1.01.01;Caixa;7000000",
            "84.429.695/0001-11;2025-12-31;2;WEG S.A.;005410;MIL;ÚLTIMO;2.01.04;Divida CP;1500000",
            "84.429.695/0001-11;2025-12-31;2;WEG S.A.;005410;MIL;ÚLTIMO;2.02.01;Divida LP;2000000",
            "84.429.695/0001-11;2025-12-31;2;WEG S.A.;005410;MIL;ÚLTIMO;2.03;Patrimonio Liquido;20000000",
            "84.429.695/0001-11;2025-12-31;2;WEG S.A.;005410;MIL;PENÚLTIMO;3.01;Receita;31000000",
        ]
    )

    parsed = parse_cvm_statement_csv(csv_sample, filing_type="DFP")
    weg = parsed[("005410", "2025-12-31")]
    assert weg.version == 2
    assert weg.revenue_brl == 38_000_000_000.0
    assert weg.net_income_brl == 6_100_000_000.0
    assert weg.net_debt_brl == -3_500_000_000.0  # Net cash
    assert weg.roe_pct == 30.5
    assert weg.net_margin_pct == 16.05


def test_compound_ipca_12m():
    rows = [{"valor": "0.39"}] * 12
    # (1.0039^12 - 1)*100 ~= 4.78%
    assert 4.7 <= compound_ipca_12m(rows) <= 4.85
