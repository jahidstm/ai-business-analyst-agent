"""Unit tests for sqlglot AST guardrails and read-only WarehouseClient."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.db_client import DEFAULT_DUCKDB_PATH, WarehouseClient
from agent.guardrails import (
    ALLOWED_WAREHOUSE_RELATIONS,
    SQLGuardrailError,
    validate_and_rewrite_sql,
)

HAS_DUCKDB = Path(DEFAULT_DUCKDB_PATH).exists()


def test_select_auto_injects_limit_200() -> None:
    res = validate_and_rewrite_sql("SELECT country, SUM(revenue) FROM fact_sales GROUP BY country")
    assert res.limit_applied is True
    assert "LIMIT 200" in res.sql.upper()
    assert res.tables_referenced == ("fact_sales",)


def test_select_preserves_smaller_limit() -> None:
    res = validate_and_rewrite_sql("SELECT * FROM v_rfm_segments LIMIT 5")
    assert res.limit_applied is False
    assert "LIMIT 5" in res.sql.upper()


def test_select_clamps_excessive_limit() -> None:
    res = validate_and_rewrite_sql("SELECT * FROM fact_sales LIMIT 5000")
    assert res.limit_applied is True
    assert "LIMIT 200" in res.sql.upper()


def test_cte_query_allowed_with_warehouse_allowlist() -> None:
    sql = """
    WITH country_totals AS (
        SELECT country, SUM(revenue) AS total_rev
        FROM fact_sales
        GROUP BY country
    )
    SELECT country, total_rev
    FROM country_totals
    ORDER BY total_rev DESC
    LIMIT 10
    """
    res = validate_and_rewrite_sql(sql, allowed_relations=ALLOWED_WAREHOUSE_RELATIONS)
    assert res.limit_applied is False
    assert res.tables_referenced == ("fact_sales",)


def test_union_select_allowed_and_limited() -> None:
    sql = (
        "SELECT order_month FROM v_monthly_revenue "
        "UNION "
        "SELECT order_month FROM v_cancellations_monthly"
    )
    res = validate_and_rewrite_sql(sql, allowed_relations=ALLOWED_WAREHOUSE_RELATIONS)
    assert res.limit_applied is True
    assert "LIMIT 200" in res.sql.upper()
    assert res.tables_referenced == ("v_cancellations_monthly", "v_monthly_revenue")


def test_trailing_semicolon_is_accepted() -> None:
    res = validate_and_rewrite_sql("SELECT segment, buyers FROM v_rfm_segments;")
    assert res.limit_applied is True
    assert res.tables_referenced == ("v_rfm_segments",)


@pytest.mark.parametrize("bad_sql", ["", "   ", ";"])
def test_blocks_empty_queries(bad_sql: str) -> None:
    with pytest.raises(SQLGuardrailError):
        validate_and_rewrite_sql(bad_sql)


@pytest.mark.parametrize(
    "bad_sql",
    [
        "SELECT * FROM fact_sales WHERE country = 'UK",
        "SELECT FROM WHERE",
    ],
)
def test_blocks_malformed_or_unclosed_quote_sql(bad_sql: str) -> None:
    with pytest.raises(SQLGuardrailError):
        validate_and_rewrite_sql(bad_sql)


@pytest.mark.parametrize(
    "stacked_sql",
    [
        "SELECT 1; DROP TABLE fact_sales;",
        "SELECT * FROM v_rfm_segments; DELETE FROM fact_sales;",
        "SELECT 1; SELECT 2;",
    ],
)
def test_blocks_stacked_queries(stacked_sql: str) -> None:
    with pytest.raises(SQLGuardrailError, match="single SQL statement"):
        validate_and_rewrite_sql(stacked_sql)


@pytest.mark.parametrize(
    "mutating_sql",
    [
        "DROP TABLE fact_sales",
        "DELETE FROM fact_sales WHERE line_id = 1",
        "UPDATE fact_sales SET revenue = 0",
        "INSERT INTO dim_customers (buyer_id) VALUES (99999)",
        "ALTER TABLE fact_sales ADD COLUMN hacked INT",
        "CREATE TABLE evil AS SELECT * FROM fact_sales",
        "TRUNCATE TABLE fact_sales",
        "COPY fact_sales TO 'dump.csv'",
        "PRAGMA table_info('fact_sales')",
        "ATTACH 'other.db' AS other",
        "SET statement_timeout = 0",
    ],
)
def test_blocks_ddl_dml_and_admin_statements(mutating_sql: str) -> None:
    with pytest.raises(SQLGuardrailError):
        validate_and_rewrite_sql(mutating_sql)


def test_blocks_select_into() -> None:
    with pytest.raises(SQLGuardrailError):
        validate_and_rewrite_sql("SELECT * INTO hacked_table FROM fact_sales")


@pytest.mark.parametrize(
    "catalog_sql",
    [
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM pg_catalog.pg_tables",
        "SELECT * FROM pg_shadow",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM duckdb_tables()",
        "SELECT * FROM duckdb_secrets()",
    ],
)
def test_blocks_system_catalogs_and_metadata_tables(catalog_sql: str) -> None:
    with pytest.raises(SQLGuardrailError):
        validate_and_rewrite_sql(catalog_sql)


@pytest.mark.parametrize(
    "file_or_fn_sql",
    [
        "SELECT * FROM read_csv_auto('secret.csv')",
        "SELECT * FROM read_parquet('data/processed/clean_lines.parquet')",
        "SELECT * FROM read_json('config.json')",
        "SELECT * FROM 'data/raw/online_retail_II.xlsx'",
        "SELECT pg_sleep(10)",
        "SELECT pg_read_file('/etc/passwd')",
    ],
)
def test_blocks_file_readers_and_dangerous_functions(file_or_fn_sql: str) -> None:
    with pytest.raises(SQLGuardrailError):
        validate_and_rewrite_sql(file_or_fn_sql)


def test_enforces_allowed_relations_allowlist() -> None:
    with pytest.raises(SQLGuardrailError, match="not in the allowed warehouse schema"):
        validate_and_rewrite_sql(
            "SELECT * FROM secret_users",
            allowed_relations=ALLOWED_WAREHOUSE_RELATIONS,
        )


def test_warehouse_client_blocks_guardrail_violation_without_hitting_db() -> None:
    client = WarehouseClient(backend="duckdb")
    res = client.execute("DROP TABLE fact_sales")
    assert res.ok is False
    assert res.error_type == "guardrail"
    assert res.to_error_feedback().startswith("[GUARDRAIL]")


@pytest.mark.skipif(not HAS_DUCKDB, reason="Local DuckDB mirror not built")
def test_warehouse_client_health_and_query_execution() -> None:
    client = WarehouseClient(backend="duckdb")
    assert client.health_check() is True

    res = client.execute(
        "SELECT segment, buyers, revenue_share_pct FROM v_rfm_segments ORDER BY total_revenue DESC"
    )
    assert res.ok is True
    assert res.limit_applied is True
    assert res.row_count == 6
    assert res.rows[0]["segment"] == "Champions"
    assert res.rows[0]["buyers"] == 1380


@pytest.mark.skipif(not HAS_DUCKDB, reason="Local DuckDB mirror not built")
def test_warehouse_client_captures_syntax_error_for_self_correction() -> None:
    client = WarehouseClient(backend="duckdb")
    res = client.execute("SELECT missing_column FROM v_rfm_segments")
    assert res.ok is False
    assert res.error_type == "syntax"
    assert res.to_error_feedback().startswith("[SYNTAX]")
