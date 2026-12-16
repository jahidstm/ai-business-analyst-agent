-- Canonical KPI views compatible with both PostgreSQL and DuckDB.

CREATE OR REPLACE VIEW v_monthly_revenue AS
WITH monthly_sales AS (
    SELECT
        order_month,
        BOOL_OR(is_partial_month) AS is_partial_month,
        ROUND(CAST(SUM(revenue) AS NUMERIC), 2) AS gross_sales_revenue,
        ROUND(CAST(SUM(CASE WHEN NOT no_buyer THEN revenue ELSE 0 END) AS NUMERIC), 2) AS identified_buyer_revenue,
        ROUND(CAST(SUM(CASE WHEN no_buyer THEN revenue ELSE 0 END) AS NUMERIC), 2) AS anonymous_revenue,
        COUNT(DISTINCT CASE WHEN NOT no_buyer THEN invoice END) AS sale_orders,
        COUNT(DISTINCT invoice) AS all_sale_invoices,
        COUNT(DISTINCT buyer_id) AS active_buyers
    FROM fact_sales
    GROUP BY order_month
),
monthly_new_buyers AS (
    SELECT
        first_order_month AS order_month,
        COUNT(*) AS new_buyers
    FROM dim_customers
    GROUP BY first_order_month
),
monthly_cancels AS (
    SELECT
        order_month,
        ROUND(CAST(SUM(cancelled_value) AS NUMERIC), 2) AS cancelled_value
    FROM fact_cancellations
    GROUP BY order_month
)
SELECT
    s.order_month,
    s.is_partial_month,
    s.gross_sales_revenue,
    s.identified_buyer_revenue,
    s.anonymous_revenue,
    s.sale_orders,
    s.all_sale_invoices,
    s.active_buyers,
    COALESCE(n.new_buyers, 0) AS new_buyers,
    s.active_buyers - COALESCE(n.new_buyers, 0) AS returning_buyers,
    COALESCE(c.cancelled_value, 0) AS cancelled_value,
    ROUND(
        CAST(100.0 * COALESCE(c.cancelled_value, 0) / NULLIF(s.gross_sales_revenue, 0) AS NUMERIC),
        2
    ) AS cancellation_rate_pct
FROM monthly_sales s
LEFT JOIN monthly_new_buyers n ON s.order_month = n.order_month
LEFT JOIN monthly_cancels c ON s.order_month = c.order_month
ORDER BY s.order_month;


CREATE OR REPLACE VIEW v_cohort_90d_retention AS
SELECT
    first_order_month AS cohort_month,
    BOOL_OR(is_dec2009_existing) AS is_dec2009_existing,
    BOOL_OR(eligible_90d_cohort) AS eligible_90d_cohort,
    COUNT(*) AS cohort_buyers,
    SUM(CASE WHEN returned_within_90d THEN 1 ELSE 0 END) AS returned_90d_buyers,
    ROUND(
        CAST(100.0 * SUM(CASE WHEN returned_within_90d THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0) AS NUMERIC),
        2
    ) AS return_rate_90d_pct,
    ROUND(CAST(AVG(first_order_value) AS NUMERIC), 2) AS avg_first_order_value
FROM dim_customers
GROUP BY first_order_month
ORDER BY first_order_month;


CREATE OR REPLACE VIEW v_buyer_rfm AS
WITH base AS (
    SELECT
        buyer_id,
        country,
        first_order_month,
        last_order_date,
        CAST(DATE '2011-12-10' - last_order_date AS INTEGER) AS recency_days,
        total_orders,
        total_revenue,
        is_dec2009_existing
    FROM dim_customers
),
ranked AS (
    SELECT
        *,
        PERCENT_RANK() OVER (ORDER BY recency_days DESC) AS r_pct,
        PERCENT_RANK() OVER (ORDER BY total_orders ASC) AS f_pct
    FROM base
),
scored AS (
    SELECT
        *,
        CASE
            WHEN r_pct >= 0.8 THEN 5
            WHEN r_pct >= 0.6 THEN 4
            WHEN r_pct >= 0.4 THEN 3
            WHEN r_pct >= 0.2 THEN 2
            ELSE 1
        END AS r_score,
        CASE
            WHEN f_pct >= 0.8 THEN 5
            WHEN f_pct >= 0.6 THEN 4
            WHEN f_pct >= 0.4 THEN 3
            WHEN f_pct >= 0.2 THEN 2
            ELSE 1
        END AS f_score
    FROM ranked
)
SELECT
    buyer_id,
    country,
    first_order_month,
    last_order_date,
    recency_days,
    total_orders,
    ROUND(CAST(total_revenue AS NUMERIC), 2) AS total_revenue,
    is_dec2009_existing,
    r_score,
    f_score,
    CASE
        WHEN r_score >= 4 AND f_score >= 4 THEN 'Champions'
        WHEN r_score >= 3 AND f_score >= 3 THEN 'Loyal'
        WHEN r_score >= 4 THEN 'New or promising'
        WHEN r_score = 3 THEN 'Cooling'
        WHEN r_score <= 2 AND f_score >= 3 THEN 'At risk'
        ELSE 'Lost'
    END AS segment
FROM scored;


CREATE OR REPLACE VIEW v_rfm_segments AS
SELECT
    segment,
    COUNT(*) AS buyers,
    ROUND(CAST(100.0 * COUNT(*) / SUM(COUNT(*)) OVER () AS NUMERIC), 2) AS buyer_share_pct,
    ROUND(CAST(SUM(total_revenue) AS NUMERIC), 2) AS total_revenue,
    ROUND(CAST(100.0 * SUM(total_revenue) / SUM(SUM(total_revenue)) OVER () AS NUMERIC), 2) AS revenue_share_pct,
    ROUND(CAST(AVG(total_revenue) AS NUMERIC), 2) AS avg_revenue_per_buyer,
    ROUND(CAST(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY recency_days) AS NUMERIC), 1) AS median_recency_days,
    ROUND(CAST(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY total_orders) AS NUMERIC), 1) AS median_orders
FROM v_buyer_rfm
GROUP BY segment
ORDER BY total_revenue DESC;


CREATE OR REPLACE VIEW v_cancellations_monthly AS
SELECT
    order_month,
    BOOL_OR(is_partial_month) AS is_partial_month,
    COUNT(*) AS cancel_lines,
    COUNT(DISTINCT invoice) AS cancel_invoices,
    ROUND(CAST(SUM(cancelled_value) AS NUMERIC), 2) AS cancelled_value,
    SUM(CASE WHEN is_same_day_reversal THEN 1 ELSE 0 END) AS same_day_reversal_lines,
    ROUND(
        CAST(SUM(CASE WHEN is_same_day_reversal THEN cancelled_value ELSE 0 END) AS NUMERIC),
        2
    ) AS same_day_reversal_value,
    ROUND(
        CAST(
            100.0 * SUM(CASE WHEN is_same_day_reversal THEN cancelled_value ELSE 0 END)
            / NULLIF(SUM(cancelled_value), 0)
            AS NUMERIC
        ),
        2
    ) AS same_day_reversal_share_pct
FROM fact_cancellations
GROUP BY order_month
ORDER BY order_month;
