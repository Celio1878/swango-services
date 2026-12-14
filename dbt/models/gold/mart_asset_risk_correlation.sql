{{
    config(
        materialized="table"
    )
}}

WITH daily_returns AS (
    SELECT
        trade_date,
        ticker,
        asset_class,
        close_price AS close_price_brl,
        CAST(daily_return_raw AS DOUBLE) AS daily_return
    FROM {{ ref("stg_b3_quotes") }}
    WHERE
        trade_date >= {{ date_sub_days("CURRENT_DATE", 375) }}
        AND NOT COALESCE(corporate_action_flag, FALSE)
        AND daily_return_raw IS NOT NULL

    UNION ALL

    SELECT
        trade_date,
        symbol AS ticker,
        'CRYPTO' AS asset_class,
        close_price_brl,
        CAST(daily_return_brl AS DOUBLE) AS daily_return
    FROM {{ ref("stg_crypto_daily") }}
    WHERE
        trade_date >= {{ date_sub_days("CURRENT_DATE", 375) }}
        AND daily_return_brl IS NOT NULL
),

macro_bench AS (
    SELECT
        ref_date AS trade_date,
        CAST(ibov_daily_return AS DOUBLE) AS ibov_return,
        CAST(cdi_annual_pct AS DOUBLE) AS cdi_annual_pct
    FROM {{ ref("stg_macro_daily") }}
    WHERE ref_date >= {{ date_sub_days("CURRENT_DATE", 375) }}
),

drawdown_calc AS (
    SELECT
        ticker,
        MIN({{ safe_divide("close_price_brl - running_peak", "NULLIF(running_peak, 0)") }}) AS max_drawdown_raw
    FROM (
        SELECT
            ticker,
            close_price_brl,
            MAX(close_price_brl) OVER (
                PARTITION BY ticker
                ORDER BY trade_date
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) AS running_peak
        FROM daily_returns
    )
    GROUP BY ticker
),

risk_stats AS (
    SELECT
        r.ticker,
        ANY_VALUE(r.asset_class) AS asset_class,
        COUNT(*) AS trading_days_obs,
        ROUND(STDDEV_SAMP(r.daily_return) * SQRT(252.0) * 100.0, 2) AS annualized_volatility_pct,
        ROUND(AVG(r.daily_return) * 252.0 * 100.0, 2) AS annualized_return_pct,
        ROUND(
            {{ safe_divide("(AVG(r.daily_return) * 252.0 * 100.0) - COALESCE(AVG(m.cdi_annual_pct), 10.5)", "NULLIF(STDDEV_SAMP(r.daily_return) * SQRT(252.0) * 100.0, 0)") }},
            2
        ) AS sharpe_vs_cdi,
        ROUND(
            {{ safe_divide("COVAR_SAMP(r.daily_return, m.ibov_return)", "NULLIF(VAR_SAMP(m.ibov_return), 0)") }},
            2
        ) AS beta_vs_ibov,
        ROUND(quantile_cont(r.daily_return, 0.05) * 100.0, 2) AS var_95_daily_pct
    FROM daily_returns r
    LEFT JOIN macro_bench m ON r.trade_date = m.trade_date
    GROUP BY r.ticker
    HAVING COUNT(*) >= 20
),

liquid_tickers AS (
    SELECT ticker
    FROM risk_stats
    WHERE trading_days_obs >= 60
),

pairwise_corr AS (
    SELECT
        a.ticker AS ticker_a,
        b.ticker AS ticker_b,
        ROUND(CORR(a.daily_return, b.daily_return), 3) AS corr_val
    FROM daily_returns a
    INNER JOIN daily_returns b
        ON a.trade_date = b.trade_date
        AND a.ticker != b.ticker
    WHERE
        EXISTS (SELECT 1 FROM liquid_tickers la WHERE la.ticker = a.ticker)
        AND EXISTS (SELECT 1 FROM liquid_tickers lb WHERE lb.ticker = b.ticker)
    GROUP BY a.ticker, b.ticker
    HAVING COUNT(*) >= 60
),

top_correlations AS (
    SELECT
        ticker_a AS ticker,
        list_slice(
            LIST(
                struct_pack(peer_ticker := ticker_b, correlation := corr_val)
                ORDER BY ABS(corr_val) DESC
            ),
            1,
            12
        ) AS top_peers
    FROM pairwise_corr
    WHERE corr_val IS NOT NULL
    GROUP BY ticker_a
)

SELECT
    rs.ticker,
    rs.asset_class,
    rs.trading_days_obs,
    COALESCE(rs.annualized_volatility_pct, 0.0) AS annualized_volatility_pct,
    ROUND(ABS(COALESCE(dd.max_drawdown_raw, 0.0)) * 100.0, 2) AS max_drawdown_pct,
    COALESCE(rs.annualized_return_pct, 0.0) AS annualized_return_pct,
    rs.sharpe_vs_cdi,
    rs.beta_vs_ibov,
    rs.var_95_daily_pct,
    COALESCE(tc.top_peers, CAST([] AS STRUCT(peer_ticker VARCHAR, correlation DOUBLE)[])) AS top_correlations
FROM risk_stats rs
LEFT JOIN drawdown_calc dd ON rs.ticker = dd.ticker
LEFT JOIN top_correlations tc ON rs.ticker = tc.ticker
