{{
    config(
        materialized="table"
    )
}}

WITH bcb_pivoted AS (
    SELECT
        CAST(ref_date AS DATE) AS ref_date,
        MAX(CASE WHEN TRIM(CAST(series_code AS VARCHAR)) = '432' THEN CAST(value AS DOUBLE) END) AS selic_raw,
        MAX(CASE WHEN TRIM(CAST(series_code AS VARCHAR)) = '4389' THEN CAST(value AS DOUBLE) END) AS cdi_raw,
        MAX(CASE WHEN TRIM(CAST(series_code AS VARCHAR)) = '433' THEN CAST(value AS DOUBLE) END) AS ipca_monthly_raw,
        MAX(CASE WHEN TRIM(CAST(series_code AS VARCHAR)) = '1' THEN CAST(value AS DOUBLE) END) AS ptax_raw,
        MAX(COALESCE(CAST(ingested_at AS TIMESTAMPTZ), CURRENT_TIMESTAMP)) AS ingested_at
    FROM {{ source("swango_bronze", "macro_series") }}
    WHERE ref_date IS NOT NULL
    GROUP BY CAST(ref_date AS DATE)
),

tesouro_ipca AS (
    SELECT
        CAST(ref_date AS DATE) AS ref_date,
        AVG(CAST(sell_rate_pct AS DOUBLE)) AS tesouro_ipca_real_pct
    FROM {{ source("swango_bronze", "tesouro_yields") }}
    WHERE
        UPPER(CAST(bond_type AS VARCHAR)) LIKE '%IPCA%'
        AND sell_rate_pct > 0
    GROUP BY CAST(ref_date AS DATE)
),

ibov AS (
    SELECT
        CAST(trade_date AS DATE) AS ref_date,
        MAX(CASE WHEN UPPER(TRIM(CAST(index_code AS VARCHAR))) = 'IBOV' THEN CAST(close_points AS DOUBLE) END) AS ibov_close,
        MAX(CASE WHEN UPPER(TRIM(CAST(index_code AS VARCHAR))) = 'IFIX' THEN CAST(close_points AS DOUBLE) END) AS ifix_close
    FROM {{ source("swango_bronze", "b3_index_daily") }}
    WHERE close_points > 0
    GROUP BY CAST(trade_date AS DATE)
),

all_dates AS (
    SELECT ref_date FROM bcb_pivoted
    UNION
    SELECT ref_date FROM tesouro_ipca
    UNION
    SELECT ref_date FROM ibov
),

calendar_joined AS (
    SELECT
        d.ref_date,
        COALESCE(
            LAST_VALUE(b.selic_raw IGNORE NULLS) OVER (ORDER BY d.ref_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
            FIRST_VALUE(b.selic_raw IGNORE NULLS) OVER (ORDER BY d.ref_date ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)
        ) AS selic_annual_pct,
        COALESCE(
            LAST_VALUE(b.cdi_raw IGNORE NULLS) OVER (ORDER BY d.ref_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
            FIRST_VALUE(b.cdi_raw IGNORE NULLS) OVER (ORDER BY d.ref_date ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)
        ) AS cdi_annual_pct,
        b.ipca_monthly_raw,
        COALESCE(
            LAST_VALUE(b.ptax_raw IGNORE NULLS) OVER (ORDER BY d.ref_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
            FIRST_VALUE(b.ptax_raw IGNORE NULLS) OVER (ORDER BY d.ref_date ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)
        ) AS ptax_usd_brl,
        COALESCE(
            LAST_VALUE(t.tesouro_ipca_real_pct IGNORE NULLS) OVER (ORDER BY d.ref_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
            FIRST_VALUE(t.tesouro_ipca_real_pct IGNORE NULLS) OVER (ORDER BY d.ref_date ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)
        ) AS tesouro_ipca_2035_real_pct,
        LAST_VALUE(i.ibov_close IGNORE NULLS) OVER (ORDER BY d.ref_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS ibov_close,
        LAST_VALUE(i.ifix_close IGNORE NULLS) OVER (ORDER BY d.ref_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS ifix_close,
        COALESCE(b.ingested_at, CURRENT_TIMESTAMP) AS ingested_at
    FROM all_dates d
    LEFT JOIN bcb_pivoted b ON d.ref_date = b.ref_date
    LEFT JOIN tesouro_ipca t ON d.ref_date = t.ref_date
    LEFT JOIN ibov i ON d.ref_date = i.ref_date
),

with_prev AS (
    SELECT
        *,
        LAG(ibov_close) OVER (ORDER BY ref_date) AS prev_ibov_close
    FROM calendar_joined
)

SELECT
    ref_date,
    ROUND(COALESCE(selic_annual_pct, 0.0), 4) AS selic_annual_pct,
    ROUND(COALESCE(cdi_annual_pct, selic_annual_pct, 0.0), 4) AS cdi_annual_pct,
    ipca_monthly_raw,
    ROUND(COALESCE(ptax_usd_brl, 0.0), 4) AS ptax_usd_brl,
    ROUND(COALESCE(tesouro_ipca_2035_real_pct, 0.0), 4) AS tesouro_ipca_2035_real_pct,
    ibov_close,
    ifix_close,
    {{ safe_divide("ibov_close - prev_ibov_close", "prev_ibov_close") }} AS ibov_daily_return,
    ingested_at
FROM with_prev
