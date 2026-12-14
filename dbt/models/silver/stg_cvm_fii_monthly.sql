{{
    config(
        materialized="incremental",
        unique_key=["cnpj", "reference_date"],
        incremental_strategy="delete+insert"
    )
}}

WITH raw_fii AS (
    SELECT
        CAST(reference_date AS DATE) AS reference_date,
        TRIM(CAST(cnpj AS VARCHAR)) AS cnpj,
        UPPER(TRIM(CAST(ticker AS VARCHAR))) AS ticker,
        TRIM(CAST(fund_name AS VARCHAR)) AS fund_name,
        COALESCE(NULLIF(TRIM(CAST(segment AS VARCHAR)), ''), 'Fundos Imobiliários') AS segment,
        CAST(patrimony_brl AS DOUBLE) AS patrimony_brl,
        CAST(shares_count AS DOUBLE) AS shares_count,
        COALESCE(
            CAST(nav_per_share_brl AS DOUBLE),
            {{ safe_divide("CAST(patrimony_brl AS DOUBLE)", "NULLIF(CAST(shares_count AS DOUBLE), 0)") }}
        ) AS nav_per_share_brl,
        CAST(monthly_dividend_per_share_brl AS DOUBLE) AS monthly_dividend_per_share_brl,
        CAST(vacancy_rate_pct AS DOUBLE) AS vacancy_rate_pct,
        CAST(version AS BIGINT) AS version,
        COALESCE(CAST(ingested_at AS TIMESTAMPTZ), CURRENT_TIMESTAMP) AS ingested_at
    FROM {{ source("swango_bronze", "cvm_fii_monthly") }}
    WHERE
        cnpj IS NOT NULL
        {% if execute and target.name != 'ci' and is_incremental() %}
        AND CAST(reference_date AS DATE) >= (
            SELECT COALESCE(MAX(reference_date), DATE '2020-01-01') - INTERVAL 400 DAY FROM {{ this }}
        )
        {% endif %}
),

deduped AS (
    SELECT *
    FROM raw_fii
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY cnpj, reference_date
        ORDER BY version DESC, ingested_at DESC
    ) = 1
)

SELECT
    reference_date,
    cnpj,
    ticker,
    fund_name,
    segment,
    patrimony_brl,
    shares_count,
    nav_per_share_brl,
    monthly_dividend_per_share_brl,
    SUM(COALESCE(monthly_dividend_per_share_brl, 0.0)) OVER (
        PARTITION BY cnpj
        ORDER BY reference_date
        ROWS BETWEEN 11 PRECEDING AND CURRENT ROW
    ) AS dividends_12m_per_share_brl,
    vacancy_rate_pct,
    version,
    ingested_at
FROM deduped
