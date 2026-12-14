"""Walk-forward time-series return & EWMA volatility forecasting (strict chronological split before scaler fit)."""

from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import get_settings
from src.etl.duckdb_loader import BRONZE_SCHEMA
from src.etl.market_feed import fetch_cached_asset_from_sqlite


def _load_price_series(
    ticker: str,
    price_history: list[dict[str, Any]] | None = None,
    duckdb_path: Path | str | None = None,
) -> tuple[list[tuple[str, float]], str]:
    clean = ticker.strip().upper().removesuffix(".SA")
    if price_history and len(price_history) >= 8:
        pts = [
            (str(p["date"]), float(p["price"]))
            for p in price_history
            if isinstance(p, dict) and p.get("price") is not None and float(p["price"]) > 0
        ]
        if len(pts) >= 8:
            return pts, "workspace_series"

    resolved = Path(duckdb_path or get_settings().effective_duckdb_path)
    if resolved.exists():
        conn = duckdb.connect(str(resolved), read_only=True)
        try:
            for sql in (
                f"SELECT CAST(trade_date AS VARCHAR), close_price FROM {BRONZE_SCHEMA}.stg_b3_quotes WHERE ticker = ? AND close_price > 0 ORDER BY trade_date ASC",
                f"SELECT CAST(trade_date AS VARCHAR), close_price_brl FROM {BRONZE_SCHEMA}.stg_crypto_daily WHERE symbol = ? AND close_price_brl > 0 ORDER BY trade_date ASC",
            ):
                try:
                    rows = conn.execute(sql, [clean]).fetchall()
                    if len(rows) >= 8:
                        return [(str(r[0]), float(r[1])) for r in rows], "dbt_duckdb_silver"
                except Exception:  # noqa: BLE001
                    continue
        finally:
            conn.close()

    cached = fetch_cached_asset_from_sqlite(clean)
    if cached and len(cached.price_history_12m) >= 6:
        pts = [(p.date, float(p.price)) for p in cached.price_history_12m if p.price > 0]
        return pts, "sqlite_gold_cache"

    return [], "unavailable"


def _build_lag_features(prices: np.ndarray, lookback: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct autoregressive return & rolling volatility features without future leakage."""
    returns = np.diff(prices) / np.maximum(prices[:-1], 1e-9)
    X_rows: list[list[float]] = []
    y_rows: list[float] = []
    base_prices: list[float] = []

    for i in range(lookback, len(returns)):
        window = returns[i - lookback : i]
        r_lag1 = float(window[-1])
        r_lag2 = float(window[-2])
        r_mean5 = float(np.mean(window))
        r_vol5 = float(np.std(window, ddof=0))
        mom_ratio = float(prices[i] / max(float(np.mean(prices[i - lookback : i + 1])), 1e-9) - 1.0)
        X_rows.append([r_lag1, r_lag2, r_mean5, r_vol5, mom_ratio])
        y_rows.append(float(returns[i]))
        base_prices.append(float(prices[i]))

    return np.asarray(X_rows, dtype=np.float64), np.asarray(y_rows, dtype=np.float64), np.asarray(base_prices, dtype=np.float64)


def run_time_series_forecast(
    ticker: str,
    *,
    horizon_days: int = 20,
    price_history: list[dict[str, Any]] | None = None,
    duckdb_path: Path | str | None = None,
) -> dict[str, Any]:
    """Chronological walk-forward return forecast with naive baseline vs Ridge vs GradientBoosting and EWMA cone."""
    series, data_source = _load_price_series(ticker, price_history=price_history, duckdb_path=duckdb_path)
    if len(series) < 8:
        raise ValueError(f"Insufficient price observations ({len(series)}) for '{ticker.upper()}' ML forecasting (need >= 8).")

    # Audit missing / non-positive entries cleanly
    valid_series: list[tuple[str, float]] = []
    missing_count = 0
    for dt_str, px in series:
        if math.isfinite(px) and px > 0:
            valid_series.append((dt_str, px))
        else:
            missing_count += 1

    dates = [d for d, _ in valid_series]
    prices = np.asarray([p for _, p in valid_series], dtype=np.float64)
    lookback = 3 if len(prices) < 20 else 5
    X, y, base_px = _build_lag_features(prices, lookback=lookback)
    if len(y) < 4:
        raise ValueError("Series too short after feature lag construction.")

    # Strict chronological split BEFORE fitting scalers or regressors
    split_idx = max(3, min(len(y) - 2, int(len(y) * 0.75)))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    test_dates = dates[lookback + 1 + split_idx :]
    test_base_px = base_px[split_idx:]
    actual_test_prices = prices[lookback + 1 + split_idx :]

    models: dict[str, Any] = {
        "naive_random_walk": None,
        "ridge_ar": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=2.5))]),
        "gradient_boosting": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", GradientBoostingRegressor(n_estimators=60, max_depth=2, learning_rate=0.06, random_state=42)),
            ]
        ),
    }

    metrics_list: list[dict[str, Any]] = []
    best_model_name = "ridge_ar"
    best_rmse = float("inf")
    best_test_preds = np.zeros_like(actual_test_prices)

    for name, pipe in models.items():
        if pipe is None:
            pred_returns = np.zeros_like(y_test)
        else:
            pipe.fit(X_train, y_train)
            pred_returns = pipe.predict(X_test)
        pred_prices = test_base_px * (1.0 + np.clip(pred_returns, -0.35, 0.35))
        mae = float(mean_absolute_error(actual_test_prices, pred_prices))
        rmse = float(math.sqrt(mean_squared_error(actual_test_prices, pred_prices)))
        r2 = float(r2_score(actual_test_prices, pred_prices)) if len(actual_test_prices) >= 2 else 0.0
        dir_acc = float(np.mean(np.sign(pred_returns) == np.sign(y_test)) * 100.0)
        metrics_list.append(
            {
                "model": name,
                "test_mae_brl": round(mae, 4),
                "test_rmse_brl": round(rmse, 4),
                "test_r2": round(r2, 4) if math.isfinite(r2) else 0.0,
                "directional_accuracy_pct": round(dir_acc, 1),
            }
        )
        if name != "naive_random_walk" and rmse < best_rmse:
            best_rmse = rmse
            best_model_name = name
            best_test_preds = pred_prices

    # Retrain selected ML pipeline on full series for out-of-sample horizon projection
    selected_pipe = models[best_model_name]
    selected_pipe.fit(X, y)

    # Estimate EWMA daily return volatility for confidence cone
    returns_all = np.diff(prices) / np.maximum(prices[:-1], 1e-9)
    ewma_var = float(np.var(returns_all)) if len(returns_all) > 1 else 0.0004
    for r in returns_all:
        ewma_var = 0.94 * ewma_var + 0.06 * float(r * r)
    step_sigma = max(0.005, min(0.08, math.sqrt(max(ewma_var, 1e-6))))

    # Determine date step spacing (daily vs monthly cache)
    is_monthly = len(dates[-1]) <= 7
    try:
        last_dt = date.fromisoformat(f"{dates[-1]}-01" if is_monthly else dates[-1][:10])
    except ValueError:
        last_dt = date.today()

    roll_prices: list[float] = [float(p) for p in prices]
    forecast_cone: list[dict[str, Any]] = []
    steps = max(5, min(horizon_days, 60))
    for step in range(1, steps + 1):
        arr = np.asarray(roll_prices, dtype=np.float64)
        rets = np.diff(arr[-lookback - 1 :]) / np.maximum(arr[-lookback - 1 : -1], 1e-9)
        feat = np.asarray(
            [
                [
                    float(rets[-1]),
                    float(rets[-2]) if len(rets) >= 2 else float(rets[-1]),
                    float(np.mean(rets)),
                    float(np.std(rets, ddof=0)),
                    float(arr[-1] / max(float(np.mean(arr[-lookback - 1 :])), 1e-9) - 1.0),
                ]
            ],
            dtype=np.float64,
        )
        pred_r = float(np.clip(selected_pipe.predict(feat)[0], -0.15, 0.15))
        # Dampen multi-step drift toward 0 to prevent compounding runaway
        damped_r = pred_r * (0.85 ** (step - 1))
        next_p50 = float(roll_prices[-1] * (1.0 + damped_r))
        spread = step_sigma * math.sqrt(step) * 1.2816
        p10 = max(0.01, next_p50 * math.exp(-spread))
        p90 = next_p50 * math.exp(spread)
        roll_prices.append(next_p50)

        next_dt = last_dt + timedelta(days=step * (30 if is_monthly else 1))
        forecast_cone.append(
            {
                "date": next_dt.strftime("%Y-%m") if is_monthly else next_dt.isoformat(),
                "p10_brl": round(p10, 2),
                "p50_brl": round(next_p50, 2),
                "p90_brl": round(p90, 2),
            }
        )

    backtest_series = [
        {
            "date": test_dates[i],
            "actual_brl": round(float(actual_test_prices[i]), 2),
            "predicted_brl": round(float(best_test_preds[i]), 2),
        }
        for i in range(len(test_dates))
    ]
    historical_tail = [{"date": dt, "price_brl": round(float(px), 2)} for dt, px in valid_series[-45:]]

    return {
        "ticker": ticker.strip().upper().removesuffix(".SA"),
        "engine": "scikit-learn",
        "data_source": data_source,
        "observations": len(valid_series),
        "missing_values_filtered": missing_count,
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "selected_model": best_model_name,
        "ewma_step_volatility_pct": round(step_sigma * 100.0, 2),
        "model_comparison": metrics_list,
        "historical_series": historical_tail,
        "backtest_series": backtest_series,
        "forecast_cone": forecast_cone,
        "cvm_disclaimer": "Statistical walk-forward backtest & volatility cone only (CVM Res. 20 — not investment advice).",
    }
