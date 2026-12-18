"""AST-based SQL guardrails using sqlglot.

Permits strictly a single read-only SELECT / WITH ... SELECT (or UNION of SELECTs),
blocks DDL/DML/admin statements, system catalogs, and file/network reader functions,
and enforces a maximum row limit (default 200).
"""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

DEFAULT_MAX_LIMIT = 200

ALLOWED_WAREHOUSE_RELATIONS: frozenset[str] = frozenset(
    {
        "fact_sales",
        "fact_cancellations",
        "dim_customers",
        "dim_products",
        "v_monthly_revenue",
        "v_cohort_90d_retention",
        "v_buyer_rfm",
        "v_rfm_segments",
        "v_cancellations_monthly",
    }
)

BLOCKED_SCHEMAS: frozenset[str] = frozenset(
    {
        "pg_catalog",
        "information_schema",
        "pg_toast",
        "pg_temp",
        "sys",
        "mysql",
        "temp",
    }
)

BLOCKED_TABLE_PREFIXES: tuple[str, ...] = (
    "pg_",
    "duckdb_",
    "sqlite_",
    "pragma_",
    "information_schema",
)

BLOCKED_FUNCTIONS: frozenset[str] = frozenset(
    {
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "read_json",
        "read_json_auto",
        "read_text",
        "read_blob",
        "glob",
        "sniff_csv",
        "query_table",
        "duckdb_secrets",
        "duckdb_settings",
        "duckdb_databases",
        "duckdb_tables",
        "duckdb_columns",
        "duckdb_extensions",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_sleep",
        "lo_import",
        "lo_export",
        "current_setting",
        "set_config",
        "copy",
    }
)

_FORBIDDEN_NODE_NAMES: tuple[str, ...] = (
    "Drop",
    "Delete",
    "Update",
    "Insert",
    "Merge",
    "Alter",
    "Create",
    "TruncateTable",
    "Copy",
    "Grant",
    "Revoke",
    "Command",
    "Pragma",
    "Set",
    "Transaction",
    "Commit",
    "Rollback",
    "Into",
    "Attach",
    "Detach",
)

_FORBIDDEN_NODE_TYPES: tuple[type[exp.Expression], ...] = tuple(
    node_cls
    for name in _FORBIDDEN_NODE_NAMES
    if isinstance((node_cls := getattr(exp, name, None)), type)
)

_FILE_PATH_MARKERS: tuple[str, ...] = (
    "/",
    "\\",
    "://",
    ".csv",
    ".parquet",
    ".json",
    ".xlsx",
    ".duckdb",
)


class SQLGuardrailError(ValueError):
    """Raised when a SQL query violates read-only safety guardrails."""


@dataclass(frozen=True)
class GuardrailResult:
    """Validated, limit-enforced SQL ready for read-only execution."""

    sql: str
    limit_applied: bool
    tables_referenced: tuple[str, ...]


def _extract_limit_int(limit_node: exp.Limit) -> int | None:
    """Return integer value of a LIMIT expression, or None if non-literal/invalid."""
    expr = limit_node.expression
    if isinstance(expr, exp.Literal) and not expr.is_string:
        try:
            return int(expr.this)
        except (TypeError, ValueError):
            return None
    return None


def _check_function_node(node: exp.Expression) -> None:
    """Reject dangerous file-reading, catalog, or sleep functions."""
    names: set[str] = set()
    if isinstance(node, exp.Anonymous) and node.name:
        names.add(node.name.lower())
    elif isinstance(node, exp.Func):
        sql_name = node.sql_name()
        if sql_name:
            names.add(sql_name.lower())
        if isinstance(node.this, str) and node.this:
            names.add(node.this.lower())

    blocked = names & BLOCKED_FUNCTIONS
    if blocked:
        fn = min(blocked)
        raise SQLGuardrailError(f"Blocked function not allowed in read-only mode: {fn}")


def validate_and_rewrite_sql(
    sql: str,
    *,
    dialect: str = "duckdb",
    max_limit: int = DEFAULT_MAX_LIMIT,
    allowed_relations: set[str] | frozenset[str] | None = None,
) -> GuardrailResult:
    """Parse, validate, and enforce a row limit on a single read-only SQL query."""
    if not sql or not sql.strip():
        raise SQLGuardrailError("SQL query is empty.")
    if max_limit <= 0:
        raise SQLGuardrailError("max_limit must be a positive integer.")

    try:
        parsed = sqlglot.parse(sql.strip(), read=dialect)
    except SqlglotError as exc:
        raise SQLGuardrailError(f"SQL syntax could not be parsed: {exc}") from exc

    statements = [stmt for stmt in parsed if stmt is not None]
    if len(statements) != 1:
        raise SQLGuardrailError(
            f"Only a single SQL statement is allowed (received {len(statements)})."
        )

    stmt = statements[0]
    if not isinstance(stmt, (exp.Select, exp.Union)):
        raise SQLGuardrailError(
            f"Only SELECT or WITH ... SELECT queries are allowed (got {type(stmt).__name__})."
        )

    # Walk full AST to block nested DDL/DML, admin commands, and dangerous functions.
    for node in stmt.walk():
        if _FORBIDDEN_NODE_TYPES and isinstance(node, _FORBIDDEN_NODE_TYPES):
            raise SQLGuardrailError(
                f"Forbidden SQL operation detected: {type(node).__name__}."
            )
        if isinstance(node, (exp.Func, exp.Anonymous)):
            _check_function_node(node)

    cte_names = {
        cte.alias_or_name.lower()
        for cte in stmt.find_all(exp.CTE)
        if cte.alias_or_name
    }
    allowed_lower = {r.lower() for r in allowed_relations} if allowed_relations is not None else None

    physical_tables: set[str] = set()
    for table in stmt.find_all(exp.Table):
        schema_name = (table.db or "").lower()
        catalog_name = (table.catalog or "").lower()
        table_name = (table.name or "").lower()

        if schema_name in BLOCKED_SCHEMAS or catalog_name in BLOCKED_SCHEMAS:
            blocked_target = schema_name or catalog_name
            raise SQLGuardrailError(
                f"Access to system schema '{blocked_target}' is not allowed."
            )
        if any(table_name.startswith(prefix) for prefix in BLOCKED_TABLE_PREFIXES):
            raise SQLGuardrailError(
                f"Access to system table '{table_name}' is not allowed."
            )
        if any(marker in table_name for marker in _FILE_PATH_MARKERS):
            raise SQLGuardrailError(
                f"Direct file or URI table reference is not allowed: '{table.name}'."
            )

        if table_name and table_name not in cte_names:
            if allowed_lower is not None and table_name not in allowed_lower:
                raise SQLGuardrailError(
                    f"Table or view '{table.name}' is not in the allowed warehouse schema."
                )
            physical_tables.add(table_name)

    # Enforce outer LIMIT <= max_limit.
    limit_node = stmt.args.get("limit")
    limit_applied = False
    if limit_node is None:
        stmt = stmt.limit(max_limit)
        limit_applied = True
    else:
        limit_val = _extract_limit_int(limit_node)
        if limit_val is None or limit_val <= 0 or limit_val > max_limit:
            stmt = stmt.limit(max_limit)
            limit_applied = True

    rewritten_sql = stmt.sql(dialect=dialect)
    return GuardrailResult(
        sql=rewritten_sql,
        limit_applied=limit_applied,
        tables_referenced=tuple(sorted(physical_tables)),
    )
