{{
    config(
        materialized="incremental",
        unique_key=["trade_date", "ticker"],
        incremental_strategy="delete+insert"
    )
}}

WITH raw_quotes AS (
    SELECT
        CAST(trade_date AS DATE) AS trade_date,
        UPPER(TRIM(CAST(ticker AS VARCHAR))) AS ticker,
        UPPER(TRIM(CAST(asset_class AS VARCHAR))) AS asset_class,
        TRIM(CAST(bdi_code AS VARCHAR)) AS bdi_code,
        TRIM(CAST(company_short_name AS VARCHAR)) AS company_short_name,
        TRIM(CAST(spec AS VARCHAR)) AS spec,
        CAST(open_price AS DOUBLE) AS open_price,
        CAST(high_price AS DOUBLE) AS high_price,
        CAST(low_price AS DOUBLE) AS low_price,
        CAST(average_price AS DOUBLE) AS average_price,
        CAST(close_price AS DOUBLE) AS close_price,
        CAST(volume_shares AS BIGINT) AS volume_shares,
        CAST(volume_financial_brl AS DOUBLE) AS volume_financial_brl,
        COALESCE(CAST(ingested_at AS TIMESTAMPTZ), CURRENT_TIMESTAMP) AS ingested_at
    FROM {{ source("swango_bronze", "cotahist_daily") }}
    WHERE
        close_price > 0
        AND ticker IS NOT NULL
        AND TRIM(CAST(ticker AS VARCHAR)) != ''
        {% if execute and target.name != 'ci' and is_incremental() %}
        AND CAST(trade_date AS DATE) >= (
            SELECT COALESCE(MAX(trade_date), DATE '2020-01-01') - INTERVAL 7 DAY FROM {{ this }}
        )
        {% endif %}
),

deduped AS (
    SELECT
        trade_date,
        ticker,
        asset_class,
        bdi_code,
        company_short_name,
        spec,
        open_price,
        high_price,
        low_price,
        average_price,
        close_price,
        volume_shares,
        volume_financial_brl,
        ingested_at
    FROM raw_quotes
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY trade_date, ticker
        ORDER BY volume_financial_brl DESC NULLS LAST, ingested_at DESC
    ) = 1
),

with_returns AS (
    SELECT
        trade_date,
        ticker,
        asset_class,
        bdi_code,
        company_short_name,
        spec,
        open_price,
        high_price,
        low_price,
        average_price,
        close_price,
        volume_shares,
        volume_financial_brl,
        LAG(close_price) OVER (PARTITION BY ticker ORDER BY trade_date) AS prev_close_price,
        ingested_at
    FROM deduped
)

SELECT
    trade_date,
    ticker,
    asset_class,
    bdi_code,
    company_short_name,
    spec,
    open_price,
    high_price,
    low_price,
    average_price,
    close_price,
    volume_shares,
    volume_financial_brl,
    {{ safe_divide("close_price - prev_close_price", "prev_close_price") }} AS daily_return_raw,
    ABS(COALESCE({{ safe_divide("close_price - prev_close_price", "prev_close_price") }}, 0.0)) > 0.45 AS corporate_action_flag,
    ingested_at
FROM with_returns
