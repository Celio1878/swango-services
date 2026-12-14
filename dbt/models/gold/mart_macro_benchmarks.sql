{{
    config(
        materialized="table"
    )
}}

WITH latest_macro AS (
    SELECT
        ref_date,
        selic_annual_pct,
        cdi_annual_pct,
        ptax_usd_brl,
        tesouro_ipca_2035_real_pct,
        ingested_at
    FROM {{ ref("stg_macro_daily") }}
    QUALIFY ROW_NUMBER() OVER (ORDER BY ref_date DESC) = 1
),

ipca_12m AS (
    SELECT
        ROUND((EXP(SUM(LN(1.0 + CAST(ipca_monthly_raw AS DOUBLE) / 100.0))) - 1.0) * 100.0, 2) AS ipca_12m_pct
    FROM (
        SELECT
            ref_date,
            ipca_monthly_raw
        FROM {{ ref("stg_macro_daily") }}
        WHERE ipca_monthly_raw IS NOT NULL
        QUALIFY ROW_NUMBER() OVER (ORDER BY ref_date DESC) <= 12
    )
),

ibov_monthly AS (
    SELECT
        LIST(
            struct_pack(
                date := {{ format_ym("ref_date") }},
                price := ROUND(CAST(ibov_close AS DOUBLE), 2)
            )
            ORDER BY ref_date ASC
        ) AS ibov_12m_series
    FROM (
        SELECT
            ref_date,
            ibov_close
        FROM {{ ref("stg_macro_daily") }}
        WHERE
            ibov_close IS NOT NULL
            AND ref_date >= {{ date_sub_days("CURRENT_DATE", 375) }}
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY {{ format_ym("ref_date") }}
            ORDER BY ref_date DESC
        ) = 1
    )
)

SELECT
    'BR_MACRO' AS id,
    lm.ref_date AS as_of_date,
    CAST(lm.selic_annual_pct AS DOUBLE) AS selic_annual_pct,
    CAST(lm.cdi_annual_pct AS DOUBLE) AS cdi_annual_pct,
    COALESCE(ip.ipca_12m_pct, 0.0) AS ipca_12m_pct,
    CAST(lm.ptax_usd_brl AS DOUBLE) AS ptax_usd_brl,
    CAST(lm.tesouro_ipca_2035_real_pct AS DOUBLE) AS tesouro_ipca_2035_real_pct,
    CAST(to_json(COALESCE(ib.ibov_12m_series, CAST([] AS STRUCT(date VARCHAR, price DOUBLE)[]))) AS VARCHAR) AS ibov_12m_series_json,
    lm.ingested_at AS updated_at
FROM latest_macro lm
CROSS JOIN ipca_12m ip
CROSS JOIN ibov_monthly ib
