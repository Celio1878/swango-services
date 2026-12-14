{{
    config(
        materialized="table"
    )
}}

WITH joined AS (
    SELECT
        f.ticker,
        f.company_name,
        f.sector,
        f.subsector,
        f.asset_class,
        f.cvm_code,
        f.cnpj,
        f.sec_cik,
        f.close_price_brl,
        f.price_change_1d_pct,
        f.price_change_12m_pct,
        f.price_history_12m,
        f.fundamentals_4q,
        f.p_l,
        f.p_vp,
        f.dy_12m_pct,
        f.roe_pct,
        f.net_margin_pct,
        f.net_debt_to_ebitda,
        f.vacancy_rate_pct,
        f.monthly_dividend_per_share_brl,
        f.last_filing_version,
        f.data_source,
        f.price_as_of_date,
        f.fundamentals_as_of_date,
        f.ingested_at,
        r.annualized_volatility_pct,
        r.max_drawdown_pct,
        r.sharpe_vs_cdi,
        r.beta_vs_ibov,
        r.var_95_daily_pct,
        r.trading_days_obs,
        r.top_correlations,
        sb.income_percentile,
        sb.quality_percentile,
        sb.valuation_percentile,
        sb.solvency_percentile,
        sb.sector_peer_count
    FROM {{ ref("mart_asset_fundamentals") }} f
    LEFT JOIN {{ ref("mart_asset_risk_correlation") }} r
        ON f.ticker = r.ticker
    LEFT JOIN {{ ref("mart_sector_benchmarks") }} sb
        ON f.ticker = sb.ticker
)

SELECT
    ticker,
    company_name,
    sector,
    subsector,
    asset_class,
    cvm_code,
    cnpj,
    sec_cik,
    close_price_brl,
    price_change_1d_pct,
    price_change_12m_pct,
    CAST(to_json(price_history_12m) AS VARCHAR) AS price_history_12m_json,
    CAST(to_json(fundamentals_4q) AS VARCHAR) AS fundamentals_4q_json,
    CAST(
        to_json(
            struct_pack(
                p_l := p_l,
                p_vp := p_vp,
                dy_12m_pct := dy_12m_pct,
                roe_pct := roe_pct,
                net_margin_pct := net_margin_pct,
                net_debt_to_ebitda := net_debt_to_ebitda,
                vacancy_rate_pct := vacancy_rate_pct,
                monthly_dividend_per_share_brl := monthly_dividend_per_share_brl
            )
        ) AS VARCHAR
    ) AS multiples_json,
    CAST(
        to_json(
            struct_pack(
                annualized_volatility_pct := COALESCE(annualized_volatility_pct, 0.0),
                max_drawdown_pct := COALESCE(max_drawdown_pct, 0.0),
                sharpe_vs_cdi := sharpe_vs_cdi,
                beta_vs_ibov := beta_vs_ibov,
                var_95_daily_pct := var_95_daily_pct,
                trading_days_obs := COALESCE(trading_days_obs, 0)
            )
        ) AS VARCHAR
    ) AS risk_metrics_json,
    CAST(
        to_json(
            struct_pack(
                income_percentile := COALESCE(income_percentile, 50.0),
                quality_percentile := COALESCE(quality_percentile, 50.0),
                valuation_percentile := COALESCE(valuation_percentile, 50.0),
                solvency_percentile := COALESCE(solvency_percentile, 50.0),
                sector_peer_count := COALESCE(sector_peer_count, 1)
            )
        ) AS VARCHAR
    ) AS sector_percentiles_json,
    CAST(to_json(COALESCE(top_correlations, CAST([] AS STRUCT(peer_ticker VARCHAR, correlation DOUBLE)[]))) AS VARCHAR) AS correlations_json,
    CAST(
        to_json(
            struct_pack(
                data_source := data_source,
                last_filing_version := last_filing_version,
                price_as_of_date := CAST(price_as_of_date AS VARCHAR),
                fundamentals_as_of_date := CAST(fundamentals_as_of_date AS VARCHAR),
                transform_engine := 'dbt-duckdb'
            )
        ) AS VARCHAR
    ) AS provenance_json,
    CAST(
        GREATEST(
            15,
            LEAST(
                98,
                ROUND(
                    62
                    + CASE WHEN dy_12m_pct >= 6 THEN 10 WHEN dy_12m_pct >= 3 THEN 5 ELSE 0 END
                    + CASE WHEN asset_class = 'FII' AND p_vp <= 0.95 THEN 12 WHEN asset_class = 'FII' AND p_vp <= 1.05 THEN 6 WHEN asset_class = 'FII' AND p_vp > 1.05 THEN -6 ELSE 0 END
                    + CASE WHEN roe_pct >= 18 THEN 10 WHEN roe_pct >= 12 THEN 4 WHEN roe_pct IS NOT NULL AND roe_pct < 6 THEN -8 ELSE 0 END
                    + CASE WHEN net_debt_to_ebitda <= 0 THEN 8 WHEN net_debt_to_ebitda <= 1.5 THEN 4 WHEN net_debt_to_ebitda > 3 THEN -12 ELSE 0 END
                    + CASE WHEN price_change_12m_pct > 10 THEN 4 WHEN price_change_12m_pct < -15 THEN -6 ELSE 0 END
                )
            )
        ) AS BIGINT
    ) AS deterministic_score,
    last_filing_version AS last_cvm_filing_version,
    ingested_at AS updated_at
FROM joined
