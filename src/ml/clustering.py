"""Asset Risk-Return Regime Clustering (StandardScaler + Silhouette K-Sweep + KMeans + 2D PCA Projection)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.etl.market_feed import list_cached_assets_from_sqlite
from src.models.schemas import B3AssetSnapshot

FEATURE_NAMES: tuple[str, ...] = (
    "price_change_12m_pct",
    "annualized_volatility_pct",
    "dy_12m_pct",
    "p_l_capped",
    "beta_vs_ibov",
    "max_drawdown_abs_pct",
)


def _extract_feature_row(asset: B3AssetSnapshot) -> list[float | None]:
    vol = asset.risk_metrics.annualized_volatility_pct if asset.risk_metrics else None
    beta = asset.risk_metrics.beta_vs_ibov if asset.risk_metrics else None
    mdd = abs(asset.risk_metrics.max_drawdown_pct) if asset.risk_metrics else None
    pl = asset.multiples.p_l if asset.multiples.p_l is not None and 0 < asset.multiples.p_l < 120 else None
    return [
        float(asset.price_change_12m_pct),
        float(vol) if vol is not None and vol > 0 else None,
        float(asset.multiples.dy_12m_pct),
        float(pl) if pl is not None else None,
        float(beta) if beta is not None else None,
        float(mdd) if mdd is not None else None,
    ]


def _describe_cluster(centroid_raw: dict[str, float]) -> str:
    ret = centroid_raw["price_change_12m_pct"]
    vol = centroid_raw["annualized_volatility_pct"]
    dy = centroid_raw["dy_12m_pct"]
    if dy >= 7.0 and vol < 24.0:
        return "Income / Low-Volatility Defenders"
    if ret >= 12.0 and vol < 30.0:
        return "Momentum & Quality Leaders"
    if vol >= 35.0:
        return "High-Beta / Elevated Volatility"
    if ret < 0.0:
        return "Drawdown / Value Contrarian"
    return "Balanced Core Regime"


def cluster_asset_regimes(
    assets: list[B3AssetSnapshot] | None = None,
    *,
    k_override: int | None = None,
) -> dict[str, Any]:
    """Cluster local asset universe into quantitative risk-return regimes with Silhouette selection & 2D PCA."""
    universe = list(assets or [])
    if len(universe) < 4:
        sqlite_assets = list_cached_assets_from_sqlite(limit=200)
        seen = {a.ticker for a in universe}
        for sa in sqlite_assets:
            if sa.ticker not in seen:
                universe.append(sa)
                seen.add(sa.ticker)

    if len(universe) < 4:
        raise ValueError("Need at least 4 assets in SQLite cache or workspace to run Regime Clustering.")

    raw_matrix = [_extract_feature_row(a) for a in universe]
    n_samples = len(raw_matrix)
    n_features = len(FEATURE_NAMES)

    # Audit missing rates before median imputation
    missing_by_col: dict[str, int] = {}
    clean_matrix = np.zeros((n_samples, n_features), dtype=np.float64)
    for col_idx, feat_name in enumerate(FEATURE_NAMES):
        vals: list[float] = [
            float(row[col_idx])  # type: ignore[arg-type]
            for row in raw_matrix
            if row[col_idx] is not None and math.isfinite(float(row[col_idx]))  # type: ignore[arg-type]
        ]
        missing_by_col[feat_name] = n_samples - len(vals)
        default_fill = 20.0 if feat_name == "annualized_volatility_pct" else (1.0 if feat_name == "beta_vs_ibov" else 0.0)
        med = float(np.median(vals)) if vals else default_fill
        for row_idx in range(n_samples):
            v = raw_matrix[row_idx][col_idx]
            clean_matrix[row_idx, col_idx] = float(v) if v is not None and math.isfinite(float(v)) else med

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(clean_matrix)

    max_k = min(6, n_samples - 1)
    sweep: list[dict[str, Any]] = []
    best_k = 2
    best_sil = -1.0

    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels)) if len(set(labels)) > 1 else 0.0
        sweep.append({"k": k, "silhouette_score": round(sil, 4), "inertia": round(float(km.inertia_), 2)})
        if sil > best_sil:
            best_sil = sil
            best_k = k

    chosen_k = max(2, min(max_k, k_override)) if k_override is not None else best_k
    final_km = KMeans(n_clusters=chosen_k, n_init=10, random_state=42)
    cluster_ids = final_km.fit_predict(X_scaled)
    final_sil = float(silhouette_score(X_scaled, cluster_ids)) if len(set(cluster_ids)) > 1 else 0.0

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    var_ratio = [round(float(v) * 100.0, 1) for v in pca.explained_variance_ratio_]

    clusters_summary: list[dict[str, Any]] = []
    cluster_labels: dict[int, str] = {}
    for cid in range(chosen_k):
        mask = cluster_ids == cid
        subset_raw = clean_matrix[mask]
        centroid_raw = {FEATURE_NAMES[j]: round(float(np.mean(subset_raw[:, j])), 2) for j in range(n_features)}
        label = _describe_cluster(centroid_raw)
        cluster_labels[cid] = label
        members = [universe[i].ticker for i in range(n_samples) if cluster_ids[i] == cid]
        clusters_summary.append(
            {
                "cluster_id": cid,
                "label": label,
                "count": len(members),
                "members": members,
                "centroid": centroid_raw,
            }
        )

    points = [
        {
            "ticker": universe[i].ticker,
            "asset_class": universe[i].asset_class,
            "sector": universe[i].sector,
            "cluster_id": int(cluster_ids[i]),
            "cluster_label": cluster_labels[int(cluster_ids[i])],
            "pc1": round(float(coords[i, 0]), 4),
            "pc2": round(float(coords[i, 1]), 4),
            "return_12m_pct": round(float(clean_matrix[i, 0]), 2),
            "volatility_pct": round(float(clean_matrix[i, 1]), 2),
            "dy_12m_pct": round(float(clean_matrix[i, 2]), 2),
        }
        for i in range(n_samples)
    ]

    return {
        "engine": "scikit-learn",
        "assets_analyzed": n_samples,
        "optimal_k": best_k,
        "selected_k": chosen_k,
        "silhouette_score": round(final_sil, 4),
        "silhouette_sweep": sweep,
        "pca_explained_variance_pct": var_ratio,
        "missing_values_imputed": missing_by_col,
        "clusters": clusters_summary,
        "points": points,
    }
