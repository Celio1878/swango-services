-- Singular data quality test: guarantees strict primary-key uniqueness before syncing to Supabase b3_asset_cache.
SELECT
    ticker,
    COUNT(*) AS row_count
FROM {{ ref("mart_b3_hot_cache") }}
GROUP BY ticker
HAVING COUNT(*) > 1
