{% macro safe_divide(numerator, denominator) -%}
CASE
    WHEN ({{ denominator }}) IS NULL OR ({{ denominator }}) = 0 THEN NULL
    ELSE CAST(({{ numerator }}) AS DOUBLE) / CAST(({{ denominator }}) AS DOUBLE)
END
{%- endmacro %}

{% macro date_sub_days(date_expr, days) -%}
(CAST(({{ date_expr }}) AS DATE) - INTERVAL ({{ days }}) DAY)
{%- endmacro %}

{% macro format_ym(date_expr) -%}
strftime(CAST(({{ date_expr }}) AS DATE), '%Y-%m')
{%- endmacro %}
