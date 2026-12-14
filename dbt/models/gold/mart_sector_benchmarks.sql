{{
    config(
        materialized="table"
    )
}}

WITH base AS (
    SELECT
        ticker,
        asset_class,
        sector,
        dy_12m_pct,
        p_vp,
        roe_pct,
        net_margin_pct,
        net_debt_to_ebitda
    FROM {{ ref("mart_asset_fundamentals") }}
)

SELECT
    ticker,
    asset_class,
    sector,
    ROUND(PERCENT_RANK() OVER (PARTITION BY asset_class, sector ORDER BY COALESCE(dy_12m_pct, 0.0) ASC) * 100.0, 1) AS income_percentile,
    ROUND(PERCENT_RANK() OVER (PARTITION BY asset_class, sector ORDER BY COALESCE(roe_pct, 0.0) ASC) * 100.0, 1) AS quality_percentile,
    ROUND(
        PERCENT_RANK() OVER (
            PARTITION BY asset_class, sector
            ORDER BY COALESCE(p_vp, 99.0) DESC
        ) * 100.0,
        1
    ) AS valuation_percentile,
    ROUND(
        PERCENT_RANK() OVER (
            PARTITION BY asset_class, sector
            ORDER BY COALESCE(net_debt_to_ebitda, 10.0) DESC
        ) * 100.0,
        1
    ) AS solvency_percentile,
    COUNT(*) OVER (PARTITION BY asset_class, sector) AS sector_peer_count
FROM base
