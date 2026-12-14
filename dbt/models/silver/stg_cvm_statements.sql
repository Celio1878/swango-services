{{
    config(
        materialized="incremental",
        unique_key=["cvm_code", "reference_date", "filing_type"],
        incremental_strategy="delete+insert"
    )
}}

WITH filtered_raw AS (
    SELECT
        CAST(reference_date AS DATE) AS reference_date,
        LPAD(TRIM(CAST(cvm_code AS VARCHAR)), 6, '0') AS cvm_code,
        TRIM(CAST(cnpj AS VARCHAR)) AS cnpj,
        UPPER(TRIM(CAST(ticker AS VARCHAR))) AS raw_ticker,
        UPPER(TRIM(CAST(statement_type AS VARCHAR))) AS statement_type,
        UPPER(TRIM(CAST(filing_type AS VARCHAR))) AS filing_type,
        TRIM(CAST(account_code AS VARCHAR)) AS account_code,
        CAST(amount_brl AS DOUBLE) AS amount_brl,
        CAST(version AS BIGINT) AS version,
        COALESCE(CAST(ingested_at AS TIMESTAMPTZ), CURRENT_TIMESTAMP) AS ingested_at
    FROM {{ source("swango_bronze", "cvm_fundamentals") }}
    WHERE
        cvm_code IS NOT NULL
        AND TRIM(CAST(account_code AS VARCHAR)) IN ('3.01', '3.05', '3.11', '1.01.01', '1', '2', '2.01.04', '2.02.01', '2.03')
        {% if execute and target.name != 'ci' and is_incremental() %}
        AND CAST(reference_date AS DATE) >= (
            SELECT COALESCE(MAX(reference_date), DATE '2020-01-01') - INTERVAL 400 DAY FROM {{ this }}
        )
        {% endif %}
),

latest_version_per_account AS (
    SELECT
        reference_date,
        cvm_code,
        cnpj,
        raw_ticker,
        filing_type,
        account_code,
        amount_brl,
        version,
        ingested_at
    FROM filtered_raw
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY cvm_code, reference_date, filing_type, account_code
        ORDER BY version DESC, ingested_at DESC
    ) = 1
),

pivoted AS (
    SELECT
        reference_date,
        cvm_code,
        ANY_VALUE(cnpj) AS cnpj,
        ANY_VALUE(raw_ticker) AS raw_ticker,
        filing_type,
        MAX(version) AS version,
        MAX(ingested_at) AS ingested_at,
        MAX(CASE WHEN account_code = '3.01' THEN amount_brl END) AS revenue_ytd_brl,
        MAX(CASE WHEN account_code = '3.05' THEN amount_brl END) AS ebit_ytd_brl,
        MAX(CASE WHEN account_code = '3.11' THEN amount_brl END) AS net_income_ytd_brl,
        MAX(CASE WHEN account_code = '1.01.01' THEN amount_brl END) AS cash_brl,
        COALESCE(MAX(CASE WHEN account_code = '2.01.04' THEN amount_brl END), 0.0)
            + COALESCE(MAX(CASE WHEN account_code = '2.02.01' THEN amount_brl END), 0.0) AS gross_debt_brl,
        MAX(CASE WHEN account_code = '2.03' THEN amount_brl END) AS shareholders_equity_brl,
        MAX(CASE WHEN account_code = '1' THEN amount_brl END) AS total_assets_brl,
        MAX(CASE WHEN account_code = '2' THEN amount_brl END) AS total_liabilities_and_equity_brl
    FROM latest_version_per_account
    GROUP BY reference_date, cvm_code, filing_type
),

registry AS (
    SELECT
        LPAD(TRIM(CAST(cvm_code AS VARCHAR)), 6, '0') AS cvm_code,
        TRIM(CAST(company_name AS VARCHAR)) AS company_name,
        UPPER(TRIM(CAST(ticker_primary AS VARCHAR))) AS ticker_primary,
        COALESCE(NULLIF(TRIM(CAST(sector AS VARCHAR)), ''), 'Outros') AS sector,
        COALESCE(TRIM(CAST(subsector AS VARCHAR)), '') AS subsector
    FROM {{ source("swango_bronze", "cvm_cad_cia") }}
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY LPAD(TRIM(CAST(cvm_code AS VARCHAR)), 6, '0')
        ORDER BY COALESCE(CAST(ingested_at AS TIMESTAMPTZ), CURRENT_TIMESTAMP) DESC
    ) = 1
),

with_prior_periods AS (
    SELECT
        p.reference_date,
        CAST(EXTRACT(YEAR FROM p.reference_date) AS BIGINT) AS fiscal_year,
        CAST(EXTRACT(QUARTER FROM p.reference_date) AS BIGINT) AS fiscal_quarter,
        p.cvm_code,
        p.cnpj,
        COALESCE(r.ticker_primary, p.raw_ticker) AS ticker_primary,
        COALESCE(r.company_name, p.cvm_code) AS company_name,
        COALESCE(r.sector, 'Outros') AS sector,
        COALESCE(r.subsector, '') AS subsector,
        p.filing_type,
        p.version,
        p.revenue_ytd_brl,
        p.ebit_ytd_brl,
        p.net_income_ytd_brl,
        p.cash_brl,
        p.gross_debt_brl,
        p.gross_debt_brl - COALESCE(p.cash_brl, 0.0) AS net_debt_brl,
        p.shareholders_equity_brl,
        p.total_assets_brl,
        p.total_liabilities_and_equity_brl,
        LAG(p.revenue_ytd_brl) OVER (
            PARTITION BY p.cvm_code, EXTRACT(YEAR FROM p.reference_date)
            ORDER BY p.reference_date
        ) AS prev_ytd_revenue_brl,
        LAG(p.ebit_ytd_brl) OVER (
            PARTITION BY p.cvm_code, EXTRACT(YEAR FROM p.reference_date)
            ORDER BY p.reference_date
        ) AS prev_ytd_ebit_brl,
        LAG(p.net_income_ytd_brl) OVER (
            PARTITION BY p.cvm_code, EXTRACT(YEAR FROM p.reference_date)
            ORDER BY p.reference_date
        ) AS prev_ytd_net_income_brl,
        p.ingested_at
    FROM pivoted p
    LEFT JOIN registry r
        ON p.cvm_code = r.cvm_code
),

standalone_quarters AS (
    SELECT
        *,
        CASE
            WHEN fiscal_quarter = 1 THEN revenue_ytd_brl
            WHEN prev_ytd_revenue_brl IS NOT NULL THEN revenue_ytd_brl - prev_ytd_revenue_brl
            ELSE revenue_ytd_brl
        END AS revenue_quarter_brl,
        CASE
            WHEN fiscal_quarter = 1 THEN ebit_ytd_brl
            WHEN prev_ytd_ebit_brl IS NOT NULL THEN ebit_ytd_brl - prev_ytd_ebit_brl
            ELSE ebit_ytd_brl
        END AS ebit_quarter_brl,
        CASE
            WHEN fiscal_quarter = 1 THEN net_income_ytd_brl
            WHEN prev_ytd_net_income_brl IS NOT NULL THEN net_income_ytd_brl - prev_ytd_net_income_brl
            ELSE net_income_ytd_brl
        END AS net_income_quarter_brl
    FROM with_prior_periods
)

SELECT
    reference_date,
    fiscal_year,
    fiscal_quarter,
    CONCAT(CAST(fiscal_year AS VARCHAR), 'Q', CAST(fiscal_quarter AS VARCHAR)) AS quarter_label,
    cvm_code,
    cnpj,
    ticker_primary,
    company_name,
    sector,
    subsector,
    filing_type,
    version,
    revenue_quarter_brl,
    ebit_quarter_brl,
    net_income_quarter_brl,
    CASE
        WHEN filing_type = 'DFP' THEN revenue_ytd_brl
        ELSE SUM(revenue_quarter_brl) OVER (
            PARTITION BY cvm_code
            ORDER BY reference_date
            ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
        )
    END AS revenue_ltm_brl,
    CASE
        WHEN filing_type = 'DFP' THEN ebit_ytd_brl
        ELSE SUM(ebit_quarter_brl) OVER (
            PARTITION BY cvm_code
            ORDER BY reference_date
            ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
        )
    END AS ebit_ltm_brl,
    CASE
        WHEN filing_type = 'DFP' THEN net_income_ytd_brl
        ELSE SUM(net_income_quarter_brl) OVER (
            PARTITION BY cvm_code
            ORDER BY reference_date
            ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
        )
    END AS net_income_ltm_brl,
    cash_brl,
    gross_debt_brl,
    net_debt_brl,
    shareholders_equity_brl,
    total_assets_brl,
    total_liabilities_and_equity_brl,
    ingested_at
FROM standalone_quarters
