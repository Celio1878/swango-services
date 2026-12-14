{{
    config(
        materialized="table"
    )
}}

WITH b3_latest AS (
    SELECT
        ticker,
        asset_class,
        company_short_name,
        trade_date AS latest_trade_date,
        close_price AS close_price_brl,
        COALESCE(daily_return_raw * 100.0, 0.0) AS price_change_1d_pct,
        ingested_at
    FROM {{ ref("stg_b3_quotes") }}
    QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY trade_date DESC) = 1
),

b3_12m_anchor AS (
    SELECT
        ticker,
        close_price AS price_12m_ago
    FROM {{ ref("stg_b3_quotes") }}
    WHERE trade_date >= {{ date_sub_days("CURRENT_DATE", 375) }}
    QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY trade_date ASC) = 1
),

b3_monthly_history AS (
    SELECT
        ticker,
        LIST(
            struct_pack(
                date := {{ format_ym("trade_date") }},
                price := ROUND(CAST(close_price AS DOUBLE), 2)
            )
            ORDER BY trade_date ASC
        ) AS price_history_12m
    FROM (
        SELECT
            ticker,
            trade_date,
            close_price
        FROM {{ ref("stg_b3_quotes") }}
        WHERE trade_date >= {{ date_sub_days("CURRENT_DATE", 375) }}
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY ticker, {{ format_ym("trade_date") }}
            ORDER BY trade_date DESC
        ) = 1
    )
    GROUP BY ticker
),

cvm_latest AS (
    SELECT
        ticker_primary,
        cvm_code,
        cnpj,
        company_name,
        sector,
        subsector,
        reference_date,
        filing_type,
        version,
        revenue_ltm_brl,
        ebit_ltm_brl,
        net_income_ltm_brl,
        net_debt_brl,
        shareholders_equity_brl,
        ROUND({{ safe_divide("net_income_ltm_brl", "NULLIF(shareholders_equity_brl, 0)") }} * 100.0, 2) AS roe_pct,
        ROUND({{ safe_divide("net_income_ltm_brl", "NULLIF(revenue_ltm_brl, 0)") }} * 100.0, 2) AS net_margin_pct,
        ROUND({{ safe_divide("net_debt_brl", "NULLIF(ebit_ltm_brl, 0)") }}, 2) AS net_debt_to_ebitda_proxy
    FROM {{ ref("stg_cvm_statements") }}
    WHERE ticker_primary IS NOT NULL
    QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker_primary ORDER BY reference_date DESC, version DESC) = 1
),

cvm_4q_history AS (
    SELECT
        ticker_primary,
        LIST(
            struct_pack(
                quarter := quarter_label,
                revenue := ROUND(CAST(revenue_quarter_brl AS DOUBLE), 2),
                ebitda := ROUND(CAST(ebit_quarter_brl AS DOUBLE), 2),
                net_income := ROUND(CAST(net_income_quarter_brl AS DOUBLE), 2)
            )
            ORDER BY reference_date ASC
        ) AS fundamentals_4q
    FROM (
        SELECT
            ticker_primary,
            reference_date,
            quarter_label,
            revenue_quarter_brl,
            ebit_quarter_brl,
            net_income_quarter_brl
        FROM {{ ref("stg_cvm_statements") }}
        WHERE ticker_primary IS NOT NULL
        QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker_primary ORDER BY reference_date DESC) <= 4
    )
    GROUP BY ticker_primary
),

fii_latest AS (
    SELECT
        ticker,
        cnpj,
        fund_name,
        segment,
        reference_date,
        version,
        nav_per_share_brl,
        monthly_dividend_per_share_brl,
        dividends_12m_per_share_brl,
        vacancy_rate_pct
    FROM {{ ref("stg_cvm_fii_monthly") }}
    WHERE ticker IS NOT NULL
    QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY reference_date DESC, version DESC) = 1
),

sec_latest AS (
    SELECT
        cik,
        us_ticker,
        bdr_ticker,
        company_name,
        period_end,
        form_type,
        revenue_usd,
        operating_income_usd,
        net_income_usd,
        equity_usd,
        cash_usd,
        long_term_debt_usd,
        ROUND({{ safe_divide("net_income_usd", "NULLIF(equity_usd, 0)") }} * 100.0, 2) AS roe_pct,
        ROUND({{ safe_divide("net_income_usd", "NULLIF(revenue_usd, 0)") }} * 100.0, 2) AS net_margin_pct,
        ROUND(
            {{ safe_divide("COALESCE(long_term_debt_usd, 0.0) - COALESCE(cash_usd, 0.0)", "NULLIF(operating_income_usd, 0)") }},
            2
        ) AS net_debt_to_ebitda_proxy
    FROM {{ ref("stg_sec_edgar_fundamentals") }}
    QUALIFY ROW_NUMBER() OVER (PARTITION BY us_ticker ORDER BY period_end DESC, filing_date DESC) = 1
),

b3_unified AS (
    SELECT
        q.ticker,
        COALESCE(c.company_name, f.fund_name, s.company_name, q.company_short_name, q.ticker) AS company_name,
        COALESCE(c.sector, f.segment, CASE WHEN q.asset_class = 'BDR' THEN 'Internacional (BDR)' ELSE 'B3 Mercado à Vista' END) AS sector,
        COALESCE(c.subsector, q.asset_class) AS subsector,
        q.asset_class,
        c.cvm_code,
        COALESCE(c.cnpj, f.cnpj) AS cnpj,
        s.cik AS sec_cik,
        ROUND(CAST(q.close_price_brl AS DOUBLE), 4) AS close_price_brl,
        ROUND(CAST(q.price_change_1d_pct AS DOUBLE), 2) AS price_change_1d_pct,
        ROUND(
            CAST(COALESCE({{ safe_divide("q.close_price_brl - a.price_12m_ago", "a.price_12m_ago") }} * 100.0, 0.0) AS DOUBLE),
            2
        ) AS price_change_12m_pct,
        COALESCE(h.price_history_12m, CAST([] AS STRUCT(date VARCHAR, price DOUBLE)[])) AS price_history_12m,
        COALESCE(q4.fundamentals_4q, CAST([] AS STRUCT(quarter VARCHAR, revenue DOUBLE, ebitda DOUBLE, net_income DOUBLE)[])) AS fundamentals_4q,
        CAST(NULL AS DOUBLE) AS p_l,
        CASE
            WHEN q.asset_class = 'FII' AND f.nav_per_share_brl > 0
                THEN ROUND(CAST({{ safe_divide("q.close_price_brl", "f.nav_per_share_brl") }} AS DOUBLE), 2)
            ELSE CAST(NULL AS DOUBLE)
        END AS p_vp,
        CASE
            WHEN q.asset_class = 'FII' AND f.dividends_12m_per_share_brl IS NOT NULL
                THEN ROUND(CAST({{ safe_divide("f.dividends_12m_per_share_brl", "q.close_price_brl") }} * 100.0 AS DOUBLE), 2)
            ELSE 0.0
        END AS dy_12m_pct,
        CAST(COALESCE(c.roe_pct, s.roe_pct) AS DOUBLE) AS roe_pct,
        CAST(COALESCE(c.net_margin_pct, s.net_margin_pct) AS DOUBLE) AS net_margin_pct,
        CAST(COALESCE(c.net_debt_to_ebitda_proxy, s.net_debt_to_ebitda_proxy) AS DOUBLE) AS net_debt_to_ebitda,
        CAST(f.vacancy_rate_pct AS DOUBLE) AS vacancy_rate_pct,
        CAST(f.monthly_dividend_per_share_brl AS DOUBLE) AS monthly_dividend_per_share_brl,
        COALESCE(
            CASE WHEN c.filing_type IS NOT NULL THEN CONCAT('CVM-', c.filing_type, '-', CAST(c.reference_date AS VARCHAR), '-v', CAST(c.version AS VARCHAR)) END,
            CASE WHEN f.reference_date IS NOT NULL THEN CONCAT('CVM-FII-', CAST(f.reference_date AS VARCHAR), '-v', CAST(f.version AS VARCHAR)) END,
            CASE WHEN s.form_type IS NOT NULL THEN CONCAT('SEC-', s.form_type, '-', CAST(s.period_end AS VARCHAR)) END,
            CONCAT('B3-COTAHIST-', CAST(q.latest_trade_date AS VARCHAR))
        ) AS last_filing_version,
        'dbt_gold_cache' AS data_source,
        q.latest_trade_date AS price_as_of_date,
        COALESCE(c.reference_date, f.reference_date, s.period_end) AS fundamentals_as_of_date,
        q.ingested_at
    FROM b3_latest q
    LEFT JOIN b3_12m_anchor a ON q.ticker = a.ticker
    LEFT JOIN b3_monthly_history h ON q.ticker = h.ticker
    LEFT JOIN cvm_latest c ON q.ticker = c.ticker_primary
    LEFT JOIN cvm_4q_history q4 ON q.ticker = q4.ticker_primary
    LEFT JOIN fii_latest f ON q.ticker = f.ticker
    LEFT JOIN sec_latest s ON q.ticker = s.bdr_ticker
),

crypto_latest AS (
    SELECT
        symbol AS ticker,
        trade_date AS latest_trade_date,
        close_price_brl,
        COALESCE(daily_return_brl * 100.0, 0.0) AS price_change_1d_pct,
        ingested_at
    FROM {{ ref("stg_crypto_daily") }}
    QUALIFY ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY trade_date DESC) = 1
),

crypto_12m_anchor AS (
    SELECT
        symbol AS ticker,
        close_price_brl AS price_12m_ago
    FROM {{ ref("stg_crypto_daily") }}
    WHERE trade_date >= {{ date_sub_days("CURRENT_DATE", 375) }}
    QUALIFY ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY trade_date ASC) = 1
),

crypto_monthly_history AS (
    SELECT
        symbol AS ticker,
        LIST(
            struct_pack(
                date := {{ format_ym("trade_date") }},
                price := ROUND(CAST(close_price_brl AS DOUBLE), 2)
            )
            ORDER BY trade_date ASC
        ) AS price_history_12m
    FROM (
        SELECT
            symbol,
            trade_date,
            close_price_brl
        FROM {{ ref("stg_crypto_daily") }}
        WHERE trade_date >= {{ date_sub_days("CURRENT_DATE", 375) }}
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY symbol, {{ format_ym("trade_date") }}
            ORDER BY trade_date DESC
        ) = 1
    )
    GROUP BY symbol
),

crypto_unified AS (
    SELECT
        c.ticker,
        CONCAT(c.ticker, ' Spot (BRL)') AS company_name,
        'Criptoativos' AS sector,
        'CRYPTO' AS subsector,
        'CRYPTO' AS asset_class,
        CAST(NULL AS VARCHAR) AS cvm_code,
        CAST(NULL AS VARCHAR) AS cnpj,
        CAST(NULL AS VARCHAR) AS sec_cik,
        ROUND(CAST(c.close_price_brl AS DOUBLE), 4) AS close_price_brl,
        ROUND(CAST(c.price_change_1d_pct AS DOUBLE), 2) AS price_change_1d_pct,
        ROUND(
            CAST(COALESCE({{ safe_divide("c.close_price_brl - a.price_12m_ago", "a.price_12m_ago") }} * 100.0, 0.0) AS DOUBLE),
            2
        ) AS price_change_12m_pct,
        COALESCE(h.price_history_12m, CAST([] AS STRUCT(date VARCHAR, price DOUBLE)[])) AS price_history_12m,
        CAST([] AS STRUCT(quarter VARCHAR, revenue DOUBLE, ebitda DOUBLE, net_income DOUBLE)[]) AS fundamentals_4q,
        CAST(NULL AS DOUBLE) AS p_l,
        CAST(NULL AS DOUBLE) AS p_vp,
        0.0 AS dy_12m_pct,
        CAST(NULL AS DOUBLE) AS roe_pct,
        CAST(NULL AS DOUBLE) AS net_margin_pct,
        CAST(NULL AS DOUBLE) AS net_debt_to_ebitda,
        CAST(NULL AS DOUBLE) AS vacancy_rate_pct,
        CAST(NULL AS DOUBLE) AS monthly_dividend_per_share_brl,
        CONCAT('CRYPTO-SPOT-', CAST(c.latest_trade_date AS VARCHAR)) AS last_filing_version,
        'crypto_public_feed' AS data_source,
        c.latest_trade_date AS price_as_of_date,
        CAST(NULL AS DATE) AS fundamentals_as_of_date,
        c.ingested_at
    FROM crypto_latest c
    LEFT JOIN crypto_12m_anchor a ON c.ticker = a.ticker
    LEFT JOIN crypto_monthly_history h ON c.ticker = h.ticker
    WHERE NOT EXISTS (SELECT 1 FROM b3_latest b WHERE b.ticker = c.ticker)
)

SELECT * FROM b3_unified
UNION ALL
SELECT * FROM crypto_unified
