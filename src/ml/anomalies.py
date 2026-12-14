"""Isolation Forest & Robust MAD Z-Score Anomaly Detection for Market Returns and Personal Cashflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest

from src.ml.forecasting import _load_price_series
from src.models.schemas import CashflowEntryIn


def detect_market_anomalies(
    ticker: str,
    *,
    price_history: list[dict[str, Any]] | None = None,
    contamination: float = 0.08,
    duckdb_path: Path | str | None = None,
) -> dict[str, Any]:
    """Detect abnormal price/return spikes using IsolationForest paired with Robust MAD Z-Score."""
    series, data_source = _load_price_series(ticker, price_history=price_history, duckdb_path=duckdb_path)
    if len(series) < 6:
        raise ValueError(f"Insufficient price observations ({len(series)}) for anomaly detection on '{ticker.upper()}'.")

    dates = [d for d, _ in series]
    prices = np.asarray([p for _, p in series], dtype=np.float64)
    returns = np.diff(prices) / np.maximum(prices[:-1], 1e-9)
    abs_rets = np.abs(returns)
    ret_dates = dates[1:]
    ret_prices = prices[1:]

    med = float(np.median(returns))
    mad = max(1e-5, float(np.median(np.abs(returns - med))))
    robust_z = (returns - med) / (1.4826 * mad)

    X = np.column_stack([returns, abs_rets])
    iso = IsolationForest(contamination=max(0.03, min(0.25, contamination)), random_state=42)
    preds = iso.fit_predict(X)
    scores = -iso.decision_function(X)

    flagged: list[dict[str, Any]] = []
    timeline: list[dict[str, Any]] = []
    for i in range(len(returns)):
        is_outlier = bool(preds[i] == -1 or abs(float(robust_z[i])) >= 2.8)
        item = {
            "date": ret_dates[i],
            "price_brl": round(float(ret_prices[i]), 2),
            "return_pct": round(float(returns[i] * 100.0), 2),
            "robust_zscore": round(float(robust_z[i]), 2),
            "isolation_score": round(float(scores[i]), 4),
            "is_anomaly": is_outlier,
        }
        timeline.append(item)
        if is_outlier:
            flagged.append(
                {
                    **item,
                    "severity": "high" if abs(float(robust_z[i])) >= 3.5 else "medium",
                    "reason": (
                        f"Return shift ({item['return_pct']:+.2f}%) exceeded 2.8 MAD sigma (z={item['robust_zscore']:+.2f})."
                    ),
                }
            )

    flagged.sort(key=lambda x: abs(float(x["robust_zscore"])), reverse=True)
    return {
        "mode": "market",
        "target": ticker.strip().upper().removesuffix(".SA"),
        "engine": "scikit-learn",
        "data_source": data_source,
        "observations": len(returns),
        "anomalies_count": len(flagged),
        "baseline_median_return_pct": round(med * 100.0, 3),
        "flagged": flagged[:15],
        "timeline": timeline[-60:],
    }


def detect_cashflow_anomalies(
    entries: list[CashflowEntryIn],
    *,
    privacy_veil: bool = False,
    contamination: float = 0.08,
) -> dict[str, Any]:
    """Detect abnormal spending/cashflow entries via IsolationForest + category MAD Z-score (Privacy Veil safe)."""
    if len(entries) < 5:
        return {
            "mode": "cashflow",
            "target": "CASHFLOW",
            "engine": "scikit-learn",
            "observations": len(entries),
            "anomalies_count": 0,
            "privacy_veil": privacy_veil,
            "flagged": [],
            "timeline": [],
        }

    amounts = np.asarray([float(e.amount_brl) for e in entries], dtype=np.float64)
    cat_medians: dict[str, float] = {}
    for cat in {e.category for e in entries}:
        cat_vals = [float(e.amount_brl) for e in entries if e.category == cat]
        cat_medians[cat] = max(1.0, float(np.median(cat_vals)))

    ratios = np.asarray([float(e.amount_brl) / cat_medians[e.category] for e in entries], dtype=np.float64)
    med_all = float(np.median(amounts))
    mad_all = max(1.0, float(np.median(np.abs(amounts - med_all))))
    robust_z = (amounts - med_all) / (1.4826 * mad_all)

    X = np.column_stack([np.log1p(amounts), ratios])
    iso = IsolationForest(contamination=max(0.03, min(0.25, contamination)), random_state=42)
    preds = iso.fit_predict(X)
    scores = -iso.decision_function(X)

    flagged: list[dict[str, Any]] = []
    timeline: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        is_outlier = bool((preds[idx] == -1 and ratios[idx] >= 1.6) or robust_z[idx] >= 3.0)
        display_amt = None if privacy_veil else round(float(entry.amount_brl), 2)
        item = {
            "date": entry.occurred_on,
            "description": entry.description,
            "category": entry.category,
            "amount_brl": display_amt,
            "category_ratio": round(float(ratios[idx]), 2),
            "robust_zscore": round(float(robust_z[idx]), 2),
            "isolation_score": round(float(scores[idx]), 4),
            "is_anomaly": is_outlier,
        }
        timeline.append(item)
        if is_outlier:
            flagged.append(
                {
                    **item,
                    "severity": "high" if ratios[idx] >= 2.5 else "medium",
                    "reason": (
                        f"{entry.category} entry is {ratios[idx]:.2f}x category median "
                        f"(z={robust_z[idx]:+.2f})."
                    ),
                }
            )

    flagged.sort(key=lambda x: float(x["category_ratio"]), reverse=True)
    return {
        "mode": "cashflow",
        "target": "CASHFLOW",
        "engine": "scikit-learn",
        "observations": len(entries),
        "anomalies_count": len(flagged),
        "privacy_veil": privacy_veil,
        "flagged": flagged[:15],
        "timeline": timeline[-60:],
    }
