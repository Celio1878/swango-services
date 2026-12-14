"""Tests for DuckDB Medallion lineage, read-only SQL security, Quick/SSE reload, scikit-learn ML, and AI endpoints."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.etl.duckdb_loader import BRONZE_SCHEMA, ensure_bronze_schema, open_duckdb_connection
from src.main import app
from src.ml.anomalies import detect_cashflow_anomalies, detect_market_anomalies
from src.ml.clustering import cluster_asset_regimes
from src.ml.feature_importance import compute_factor_importance
from src.ml.forecasting import run_time_series_forecast
from src.models.schemas import (
    AssetClass,
    AssetMultiples,
    AssetRiskMetrics,
    B3AssetSnapshot,
    CashflowEntryIn,
)
from src.services.warehouse import execute_readonly_sql, inspect_medallion_lineage


def _sample_price_history(n: int = 36, spike_idx: int | None = None) -> list[dict[str, Any]]:
    start = date(2026, 9, 1)
    out: list[dict[str, Any]] = []
    px = 35.0
    for i in range(n):
        step_ret = 0.004 if i % 3 else -0.002
        if spike_idx is not None and i == spike_idx:
            step_ret = 0.24
        px *= 1.0 + step_ret
        out.append({"date": (start + timedelta(days=i)).isoformat(), "price": round(px, 2)})
    return out


def _sample_assets() -> list[B3AssetSnapshot]:
    specs: list[tuple[str, AssetClass, str, float, float, float, float, float]] = [
        ("WEGE3", "STOCK", "Bens Industriais", 52.0, 22.0, 1.4, 21.0, 0.85),
        ("ITUB4", "STOCK", "Financeiro", 36.0, 14.0, 7.2, 19.5, 0.92),
        ("PETR4", "STOCK", "Petróleo", 38.0, 31.0, 14.5, 29.0, 1.18),
        ("VALE3", "STOCK", "Mineração", 61.0, -8.0, 8.9, 25.0, 1.08),
        ("MXRF11", "FII", "Fundos Imobiliários", 10.1, 4.0, 11.4, 9.5, 0.32),
        ("BTC", "CRYPTO", "Criptoativos", 520000.0, 68.0, 0.0, 56.0, 1.45),
        ("IVVB11", "ETF", "Índices", 340.0, 24.0, 1.1, 16.5, 0.90),
    ]
    hist = [{"date": p["date"][:7], "price": p["price"]} for p in _sample_price_history(12)]
    out: list[B3AssetSnapshot] = []
    for tk, cls, sec, px, ret12, dy, vol, beta in specs:
        out.append(
            B3AssetSnapshot(
                ticker=tk,
                company_name=tk,
                sector=sec,
                asset_class=cls,
                close_price_brl=px,
                price_change_1d_pct=0.5,
                price_change_12m_pct=ret12,
                price_history_12m=hist,  # type: ignore[arg-type]
                multiples=AssetMultiples(dy_12m_pct=dy, p_l=9.5, roe_pct=18.0),
                risk_metrics=AssetRiskMetrics(
                    annualized_volatility_pct=vol,
                    max_drawdown_pct=-vol * 0.6,
                    sharpe_vs_cdi=round((ret12 - 11.0) / max(vol, 1.0), 2),
                    beta_vs_ibov=beta,
                    trading_days_obs=252,
                ),
                deterministic_score=74,
                data_source="dbt_gold_cache",
            )
        )
    return out


def test_readonly_duckdb_sql_security_and_lineage(tmp_path: Path) -> None:
    db_file = tmp_path / "swango.duckdb"
    conn = open_duckdb_connection(db_file)
    try:
        ensure_bronze_schema(conn)
        conn.execute(
            f"""
            INSERT INTO {BRONZE_SCHEMA}.b3_index_daily (trade_date, index_code, close_points, daily_return_pct, source)
            VALUES (DATE '2026-12-10', 'IBOV', 129500.0, 0.75, 'test')
            """
        )
    finally:
        conn.close()

    res = execute_readonly_sql(
        f"SELECT index_code, close_points FROM {BRONZE_SCHEMA}.b3_index_daily",
        duckdb_path=db_file,
        max_rows=50,
    )
    assert res["row_count"] == 1
    assert res["rows"][0]["index_code"] == "IBOV"

    for dangerous_sql in (
        "DROP TABLE swango_market.b3_index_daily",
        "DELETE FROM swango_market.b3_index_daily",
        "SELECT 1; DROP TABLE swango_market.b3_index_daily",
        "COPY (SELECT 1) TO '/tmp/out.csv'",
        "PRAGMA table_info('swango_market.b3_index_daily')",
        "ATTACH '/tmp/other.duckdb' AS x",
    ):
        with pytest.raises(ValueError):
            execute_readonly_sql(dangerous_sql, duckdb_path=db_file)

    lineage = inspect_medallion_lineage(duckdb_path=db_file, dbt_dir=tmp_path / "no_dbt")
    assert lineage["duckdb_exists"] is True
    assert lineage["summary"]["bronze_count"] >= 9
    assert any(n["name"] == "b3_index_daily" and n["row_count"] == 1 for n in lineage["nodes"])


def test_ml_forecasting_clustering_anomalies_and_importance() -> None:
    history = _sample_price_history(36, spike_idx=22)
    fc = run_time_series_forecast("WEGE3", horizon_days=10, price_history=history)
    assert fc["selected_model"] in {"ridge_ar", "gradient_boosting"}
    assert fc["train_samples"] > 0 and fc["test_samples"] > 0
    assert len(fc["forecast_cone"]) == 10
    for pt in fc["forecast_cone"]:
        assert pt["p10_brl"] <= pt["p50_brl"] <= pt["p90_brl"]

    assets = _sample_assets()
    cl = cluster_asset_regimes(assets)
    assert 2 <= cl["selected_k"] <= 6
    assert len(cl["points"]) == len(assets)
    assert len(cl["pca_explained_variance_pct"]) == 2

    mkt_anom = detect_market_anomalies("WEGE3", price_history=history)
    assert mkt_anom["anomalies_count"] >= 1

    entries = [
        CashflowEntryIn(entry_type="expense", category="Alimentação", description="Supermercado", amount_brl=320.0),
        CashflowEntryIn(entry_type="expense", category="Alimentação", description="Padaria", amount_brl=45.0),
        CashflowEntryIn(entry_type="expense", category="Alimentação", description="Restaurante", amount_brl=110.0),
        CashflowEntryIn(entry_type="expense", category="Alimentação", description="Mercado Mensal", amount_brl=290.0),
        CashflowEntryIn(entry_type="expense", category="Alimentação", description="Fatura Extra", amount_brl=3800.0),
    ]
    cf_anom = detect_cashflow_anomalies(entries, privacy_veil=True)
    assert cf_anom["privacy_veil"] is True
    assert cf_anom["anomalies_count"] >= 1
    assert all(item["amount_brl"] is None for item in cf_anom["timeline"])

    fi = compute_factor_importance(assets)
    assert len(fi["features"]) == 6
    assert abs(sum(f["share_pct"] for f in fi["features"]) - 100.0) <= 1.0


def test_ml_and_warehouse_api_routes() -> None:
    client = TestClient(app)
    res_bad = client.post("/v1/markets/warehouse/query", json={"sql": "DROP TABLE x"})
    assert res_bad.status_code == 400

    res_lin = client.get("/v1/markets/warehouse/lineage")
    assert res_lin.status_code == 200
    assert "starter_queries" in res_lin.json()

    res_fc = client.post(
        "/v1/ml/forecast",
        json={"ticker": "WEGE3", "horizon_days": 8, "price_history": _sample_price_history(24)},
    )
    assert res_fc.status_code == 200
    assert len(res_fc.json()["forecast_cone"]) == 8

    res_cl = client.post(
        "/v1/ml/clusters",
        json={"assets": [a.model_dump() for a in _sample_assets()]},
    )
    assert res_cl.status_code == 200
    assert res_cl.json()["assets_analyzed"] == 7

    res_explain = client.post(
        "/v1/ai/explain-chart",
        json={
            "chart_type": "forecast_cone",
            "title": "WEGE3 Walk-Forward Cone",
            "language": "en",
            "privacy_veil": True,
            "data_summary": {"ticker": "WEGE3", "selected_model": "ridge_ar", "test_rmse_brl": 0.42},
        },
    )
    assert res_explain.status_code == 200
    assert res_explain.json()["critic"]["passed"] is True


def test_ml_routes_auto_hydrate_when_unseeded_and_risk_metrics_computed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sqlmodel import create_engine

    from src.core.db import set_engine
    from src.etl.market_feed import _compute_live_risk_metrics
    from src.models.schemas import PricePoint
    from src.routers import ml as ml_router

    prices = [float(p["price"]) for p in _sample_price_history(30)]
    rm = _compute_live_risk_metrics(prices, periods_per_year=52, cdi_annual_pct=11.0)
    assert rm is not None
    assert rm.annualized_volatility_pct > 0
    assert rm.max_drawdown_pct <= 0

    db_file = tmp_path / "ml_autohydrate.db"
    set_engine(create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False}))
    monkeypatch.setenv("SWANGO_DUCKDB_PATH", str(tmp_path / "missing_ml.duckdb"))

    rich_history = [PricePoint(**p) for p in _sample_price_history(30)]
    sample_by_ticker = {a.ticker: a.model_copy(update={"price_history_12m": rich_history}) for a in _sample_assets()}

    async def fake_fetch_quote(ticker: str, **_kwargs: Any) -> B3AssetSnapshot | None:
        return sample_by_ticker.get(ticker.upper())

    monkeypatch.setattr(ml_router, "fetch_live_b3_quote", fake_fetch_quote)
    client = TestClient(app)

    # Forecast even if client accidentally passed a 1-point price_history
    fc_res = client.post(
        "/v1/ml/forecast",
        json={
            "ticker": "BTC",
            "horizon_days": 12,
            "price_history": [{"date": "2026-12", "price": 520000.0}],
        },
    )
    assert fc_res.status_code == 200
    assert fc_res.json()["engine"] == "scikit-learn"
    assert fc_res.json()["auto_hydrated"] is True
    assert len(fc_res.json()["forecast_cone"]) == 12

    cl_res = client.post("/v1/ml/clusters", json={"assets": []})
    assert cl_res.status_code == 200
    assert cl_res.json()["engine"] == "scikit-learn"
    assert cl_res.json()["assets_analyzed"] >= 4

    fi_res = client.post("/v1/ml/feature-importance", json={"assets": []})
    assert fi_res.status_code == 200
    assert len(fi_res.json()["features"]) == 6
