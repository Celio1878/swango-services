-- Singular data quality test: flags material CVM accounting equation mismatches (> 1% tolerance).
SELECT
    cvm_code,
    reference_date,
    total_assets_brl,
    total_liabilities_and_equity_brl
FROM {{ ref("stg_cvm_statements") }}
WHERE
    total_assets_brl IS NOT NULL
    AND total_liabilities_and_equity_brl IS NOT NULL
    AND total_assets_brl > 0
    AND ABS(total_assets_brl - total_liabilities_and_equity_brl) / total_assets_brl > 0.01
