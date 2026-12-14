{{
    config(
        materialized="incremental",
        unique_key=["trade_date", "symbol"],
        incremental_strategy="delete+insert"
    )
}}

WITH raw_crypto AS (
    SELECT
        CAST(trade_date AS DATE) AS trade_date,
        UPPER(TRIM(CAST(symbol AS VARCHAR))) AS symbol,
        UPPER(TRIM(CAST(quote_asset AS VARCHAR))) AS quote_asset,
        CAST(open_usd AS DOUBLE) AS open_usd,
        CAST(high_usd AS DOUBLE) AS high_usd,
        CAST(low_usd AS DOUBLE) AS low_usd,
        CAST(close_usd AS DOUBLE) AS close_usd,
        CAST(volume_base AS DOUBLE) AS volume_base,
        CAST(volume_quote_usd AS DOUBLE) AS volume_quote_usd,
        TRIM(CAST(source AS VARCHAR)) AS source,
        COALESCE(CAST(ingested_at AS TIMESTAMPTZ), CURRENT_TIMESTAMP) AS ingested_at
    FROM {{ source("swango_bronze", "crypto_ohlcv") }}
    WHERE
        close_usd > 0
        AND symbol IS NOT NULL
        {% if execute and target.name != 'ci' and is_incremental() %}
        AND CAST(trade_date AS DATE) >= (
            SELECT COALESCE(MAX(trade_date), DATE '2022-01-01') - INTERVAL 7 DAY FROM {{ this }}
        )
        {% endif %}
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY CAST(trade_date AS DATE), UPPER(TRIM(CAST(symbol AS VARCHAR)))
        ORDER BY COALESCE(CAST(ingested_at AS TIMESTAMPTZ), CURRENT_TIMESTAMP) DESC
    ) = 1
),

macro_ptax AS (
    SELECT
        ref_date,
        ptax_usd_brl
    FROM {{ ref("stg_macro_daily") }}
),

joined AS (
    SELECT
        c.trade_date,
        c.symbol,
        c.quote_asset,
        c.open_usd,
        c.high_usd,
        c.low_usd,
        c.close_usd,
        COALESCE(NULLIF(m.ptax_usd_brl, 0), 5.5) AS ptax_usd_brl,
        ROUND(c.close_usd * COALESCE(NULLIF(m.ptax_usd_brl, 0), 5.5), 4) AS close_price_brl,
        c.volume_base,
        c.volume_quote_usd,
        c.source,
        c.ingested_at
    FROM raw_crypto c
    LEFT JOIN macro_ptax m
        ON c.trade_date = m.ref_date
),

with_prev AS (
    SELECT
        *,
        LAG(close_price_brl) OVER (PARTITION BY symbol ORDER BY trade_date) AS prev_close_brl
    FROM joined
)

SELECT
    trade_date,
    symbol,
    quote_asset,
    open_usd,
    high_usd,
    low_usd,
    close_usd,
    ptax_usd_brl,
    close_price_brl,
    volume_base,
    volume_quote_usd,
    {{ safe_divide("close_price_brl - prev_close_brl", "prev_close_brl") }} AS daily_return_brl,
    source,
    ingested_at
FROM with_prev
