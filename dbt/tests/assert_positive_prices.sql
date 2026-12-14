-- Singular data quality test: fails if any Gold hot-cache asset has a non-positive price.
SELECT
    ticker,
    close_price_brl
FROM {{ ref("mart_b3_hot_cache") }}
WHERE close_price_brl <= 0 OR close_price_brl IS NULL
