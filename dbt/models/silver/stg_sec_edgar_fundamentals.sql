{{
    config(
        materialized="incremental",
        unique_key=["cik", "period_end", "form_type"],
        incremental_strategy="delete+insert"
    )
}}

WITH raw_facts AS (
    SELECT
        CAST(filing_date AS DATE) AS filing_date,
        CAST(period_end AS DATE) AS period_end,
        LPAD(TRIM(CAST(cik AS VARCHAR)), 10, '0') AS cik,
        UPPER(TRIM(CAST(us_ticker AS VARCHAR))) AS us_ticker,
        UPPER(TRIM(CAST(bdr_ticker AS VARCHAR))) AS bdr_ticker,
        TRIM(CAST(company_name AS VARCHAR)) AS company_name,
        UPPER(TRIM(CAST(form_type AS VARCHAR))) AS form_type,
        TRIM(CAST(concept AS VARCHAR)) AS concept,
        CAST(value AS DOUBLE) AS value,
        CAST(fiscal_year AS BIGINT) AS fiscal_year,
        UPPER(TRIM(CAST(fiscal_period AS VARCHAR))) AS fiscal_period,
        COALESCE(CAST(ingested_at AS TIMESTAMPTZ), CURRENT_TIMESTAMP) AS ingested_at
    FROM {{ source("swango_bronze", "sec_edgar_facts") }}
    WHERE
        us_ticker IS NOT NULL
        AND UPPER(TRIM(CAST(form_type AS VARCHAR))) IN ('10-K', '10-Q', '20-F')
        {% if execute and target.name != 'ci' and is_incremental() %}
        AND CAST(period_end AS DATE) >= (
            SELECT COALESCE(MAX(period_end), DATE '2020-01-01') - INTERVAL 400 DAY FROM {{ this }}
        )
        {% endif %}
),

latest_per_concept AS (
    SELECT *
    FROM raw_facts
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY cik, period_end, form_type, concept
        ORDER BY filing_date DESC, ingested_at DESC
    ) = 1
)

SELECT
    period_end,
    MAX(filing_date) AS filing_date,
    cik,
    ANY_VALUE(us_ticker) AS us_ticker,
    ANY_VALUE(bdr_ticker) AS bdr_ticker,
    ANY_VALUE(company_name) AS company_name,
    form_type,
    MAX(fiscal_year) AS fiscal_year,
    ANY_VALUE(fiscal_period) AS fiscal_period,
    MAX(CASE WHEN concept IN ('Revenues', 'RevenueFromContractWithCustomerExcludingAssessedTax', 'SalesRevenueNet') THEN value END) AS revenue_usd,
    MAX(CASE WHEN concept IN ('OperatingIncomeLoss') THEN value END) AS operating_income_usd,
    MAX(CASE WHEN concept IN ('NetIncomeLoss') THEN value END) AS net_income_usd,
    MAX(CASE WHEN concept IN ('StockholdersEquity', 'StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest') THEN value END) AS equity_usd,
    MAX(CASE WHEN concept IN ('CashAndCashEquivalentsAtCarryingValue') THEN value END) AS cash_usd,
    MAX(CASE WHEN concept IN ('LongTermDebt', 'LongTermDebtNoncurrent') THEN value END) AS long_term_debt_usd,
    MAX(CASE WHEN concept IN ('CommonStockSharesOutstanding', 'WeightedAverageNumberOfDilutedSharesOutstanding') THEN value END) AS shares_outstanding,
    MAX(ingested_at) AS ingested_at
FROM latest_per_concept
GROUP BY period_end, cik, form_type
