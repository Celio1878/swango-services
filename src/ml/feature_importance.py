"""RandomForest + Permutation Feature Importance for Risk-Adjusted Return Attribution."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, cross_val_score

from src.etl.market_feed import list_cached_assets_from_sqlite
from src.models.schemas import B3AssetSnapshot

FACTOR_LABELS: tuple[tuple[str, str, str], ...] = (
    ("dy_12m_pct", "Dividend Yield 12m %", "Dividend Yield 12m %"),
    ("annualized_volatility_pct", "Annualized Volatility %", "Volatilidade Anualizada %"),
    ("max_drawdown_abs_pct", "Max Drawdown Magnitude %", "Magnitude Drawdown Máx %"),
    ("beta_vs_ibov", "IBOV Beta Sensitivity", "Sensibilidade Beta IBOV"),
    ("p_l_inverse", "Earnings Yield (1 / P/L)", "Earnings Yield (1 / P/L)"),
    ("roe_pct", "Return on Equity (ROE %)", "Retorno s/ Patrimônio (ROE %)"),
)


def compute_factor_importance(assets: list[B3AssetSnapshot] | None = None) -> dict[str, Any]:
    """Rank cross-sectional quantitative drivers of Sharpe / Risk-Adjusted Return via RandomForest + Permutation Importance."""
    universe = list(assets or [])
    if len(universe) < 6:
        sqlite_assets = list_cached_assets_from_sqlite(limit=200)
        seen = {a.ticker for a in universe}
        for sa in sqlite_assets:
            if sa.ticker not in seen:
                universe.append(sa)
                seen.add(sa.ticker)

    if len(universe) < 4:
        raise ValueError("Need at least 4 assets to compute Permutation Feature Importance.")

    rows: list[list[float]] = []
    targets: list[float] = []
    for a in universe:
        dy = float(a.multiples.dy_12m_pct)
        vol = float(a.risk_metrics.annualized_volatility_pct) if (a.risk_metrics and a.risk_metrics.annualized_volatility_pct > 0) else 22.0
        mdd = abs(float(a.risk_metrics.max_drawdown_pct)) if a.risk_metrics else 18.0
        beta = float(a.risk_metrics.beta_vs_ibov) if (a.risk_metrics and a.risk_metrics.beta_vs_ibov is not None) else 1.0
        ey = (100.0 / float(a.multiples.p_l)) if (a.multiples.p_l is not None and a.multiples.p_l > 0.5) else 6.0
        roe = float(a.multiples.roe_pct) if a.multiples.roe_pct is not None else 12.0
        # Target: Sharpe if available else risk-adjusted excess score proxy
        if a.risk_metrics and a.risk_metrics.sharpe_vs_cdi is not None and math.isfinite(a.risk_metrics.sharpe_vs_cdi):
            y_val = float(a.risk_metrics.sharpe_vs_cdi)
        else:
            y_val = float(a.price_change_12m_pct) / max(vol, 5.0)
        rows.append([dy, vol, mdd, beta, ey, roe])
        targets.append(y_val)

    X = np.asarray(rows, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)

    rf = RandomForestRegressor(n_estimators=120, max_depth=4, random_state=42)
    n_splits = max(2, min(5, len(y)))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_mae = -cross_val_score(rf, X, y, cv=kf, scoring="neg_mean_absolute_error")

    rf.fit(X, y)
    perm = permutation_importance(rf, X, y, n_repeats=12, random_state=42)

    features: list[dict[str, Any]] = []
    total_pos = max(1e-9, float(sum(max(0.0, float(v)) for v in perm.importances_mean)))
    for idx, (key, label_en, label_pt) in enumerate(FACTOR_LABELS):
        mean_imp = float(perm.importances_mean[idx])
        std_imp = float(perm.importances_std[idx])
        features.append(
            {
                "feature": key,
                "label_en": label_en,
                "label_pt": label_pt,
                "importance_mean": round(mean_imp, 4),
                "importance_std": round(std_imp, 4),
                "share_pct": round(max(0.0, mean_imp) / total_pos * 100.0, 1),
            }
        )

    features.sort(key=lambda f: float(f["importance_mean"]), reverse=True)
    return {
        "engine": "scikit-learn",
        "assets_analyzed": len(universe),
        "target_metric": "sharpe_vs_cdi_proxy",
        "cv_folds": n_splits,
        "cv_mae": round(float(np.mean(cv_mae)), 4),
        "features": features,
        "cvm_disclaimer": "Cross-sectional factor attribution for research analysis only (CVM Res. 20).",
    }
