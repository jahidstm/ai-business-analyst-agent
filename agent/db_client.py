"""Read-only warehouse client supporting DuckDB and PostgreSQL.

Every query passes through sqlglot AST guardrails before execution, runs under a
strict timeout, and returns structured errors for agent self-correction.
"""

from __future__ import annotations

import datetime as dt
import os
import threading
import time
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import psycopg
from dotenv import load_dotenv

from agent.guardrails import (
    ALLOWED_WAREHOUSE_RELATIONS,
    DEFAULT_MAX_LIMIT,
    SQLGuardrailError,
    validate_and_rewrite_sql,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DUCKDB_PATH = ROOT / "data" / "retail_readonly.duckdb"
DEFAULT_TIMEOUT_MS = 5000


def _normalize_value(value: Any) -> Any:
    """Convert database scalars to JSON-friendly Python primitives."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (dt.datetime, dt.date)):
        return value.isoformat()
    return value


@dataclass
class QueryResult:
    """Structured result returned by WarehouseClient.execute()."""

    ok: bool
    sql: str
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    row_count: int = 0
    limit_applied: bool = False
    elapsed_ms: float = 0.0
    error_type: str | None = None
    error_message: str | None = None

    def to_error_feedback(self) -> str:
        """Format a concise error message for the agent's SQL self-correction loop."""
        if self.ok:
            return ""
        kind = (self.error_type or "error").upper()
        msg = self.error_message or "Unknown database error."
        return f"[{kind}] {msg}"


class WarehouseClient:
    """Safe, read-only SQL execution client for DuckDB or PostgreSQL."""

    def __init__(
        self,
        *,
        backend: str | None = None,
        duckdb_path: str | Path | None = None,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        max_rows: int = DEFAULT_MAX_LIMIT,
        enforce_allowlist: bool = True,
    ) -> None:
        load_dotenv()
        self.backend = (backend or os.getenv("DB_BACKEND", "duckdb")).strip().lower()
        if self.backend not in ("duckdb", "postgres"):
            raise ValueError(f"Unsupported DB_BACKEND: {self.backend!r}")

        raw_duckdb = duckdb_path or os.getenv("DUCKDB_PATH", str(DEFAULT_DUCKDB_PATH))
        self.duckdb_path = Path(raw_duckdb)
        self.timeout_ms = timeout_ms
        self.max_rows = max_rows
        self.enforce_allowlist = enforce_allowlist
        self.dialect = "postgres" if self.backend == "postgres" else "duckdb"

        self._pg_host = os.getenv("POSTGRES_HOST", "localhost")
        self._pg_port = os.getenv("POSTGRES_PORT", "5432")
        self._pg_db = os.getenv("POSTGRES_DB", "retail_warehouse")
        self._pg_user = os.getenv("POSTGRES_USER", "analyst_readonly")
        self._pg_password = os.getenv("POSTGRES_PASSWORD", "analyst_readonly_pass")

    def execute(self, sql: str) -> QueryResult:
        """Validate SQL with guardrails and execute read-only with timeout protection."""
        start = time.perf_counter()
        allowed = ALLOWED_WAREHOUSE_RELATIONS if self.enforce_allowlist else None
        try:
            guarded = validate_and_rewrite_sql(
                sql,
                dialect=self.dialect,
                max_limit=self.max_rows,
                allowed_relations=allowed,
            )
        except SQLGuardrailError as exc:
            return QueryResult(
                ok=False,
                sql=sql,
                elapsed_ms=round((time.perf_counter() - start) * 1000, 2),
                error_type="guardrail",
                error_message=str(exc),
            )

        if self.backend == "duckdb":
            return self._execute_duckdb(guarded.sql, guarded.limit_applied, start)
        return self._execute_postgres(guarded.sql, guarded.limit_applied, start)

    def _execute_duckdb(
        self, sql: str, limit_applied: bool, start: float
    ) -> QueryResult:
        if not self.duckdb_path.exists():
            return QueryResult(
                ok=False,
                sql=sql,
                limit_applied=limit_applied,
                elapsed_ms=round((time.perf_counter() - start) * 1000, 2),
                error_type="database",
                error_message=f"DuckDB file not found: {self.duckdb_path}",
            )

        con = duckdb.connect(str(self.duckdb_path), read_only=True)
        timer = threading.Timer(self.timeout_ms / 1000.0, con.interrupt)
        timer.daemon = True
        timer.start()
        try:
            cur = con.execute(sql)
            columns = [desc[0] for desc in (cur.description or [])]
            raw_rows = cur.fetchall()
            rows = [
                {col: _normalize_value(val) for col, val in zip(columns, row, strict=True)}
                for row in raw_rows
            ]
            return QueryResult(
                ok=True,
                sql=sql,
                columns=columns,
                rows=rows,
                row_count=len(rows),
                limit_applied=limit_applied,
                elapsed_ms=round((time.perf_counter() - start) * 1000, 2),
            )
        except duckdb.InterruptException:
            return QueryResult(
                ok=False,
                sql=sql,
                limit_applied=limit_applied,
                elapsed_ms=round((time.perf_counter() - start) * 1000, 2),
                error_type="timeout",
                error_message=f"Query exceeded {self.timeout_ms}ms timeout and was cancelled.",
            )
        except (
            duckdb.BinderException,
            duckdb.ParserException,
            duckdb.CatalogException,
            duckdb.ConversionException,
        ) as exc:
            return QueryResult(
                ok=False,
                sql=sql,
                limit_applied=limit_applied,
                elapsed_ms=round((time.perf_counter() - start) * 1000, 2),
                error_type="syntax",
                error_message=str(exc).strip(),
            )
        except duckdb.Error as exc:
            return QueryResult(
                ok=False,
                sql=sql,
                limit_applied=limit_applied,
                elapsed_ms=round((time.perf_counter() - start) * 1000, 2),
                error_type="database",
                error_message=str(exc).strip(),
            )
        finally:
            timer.cancel()
            con.close()

    def _execute_postgres(
        self, sql: str, limit_applied: bool, start: float
    ) -> QueryResult:
        dsn = (
            f"host={self._pg_host} port={self._pg_port} dbname={self._pg_db} "
            f"user={self._pg_user} password={self._pg_password}"
        )
        options = f"-c statement_timeout={self.timeout_ms} -c default_transaction_read_only=on"
        try:
            with psycopg.connect(dsn, options=options) as conn, conn.cursor() as cur:
                cur.execute(sql)
                columns = [desc.name for desc in (cur.description or [])]
                raw_rows = cur.fetchall()
                rows = [
                    {col: _normalize_value(val) for col, val in zip(columns, row, strict=True)}
                    for row in raw_rows
                ]
                return QueryResult(
                    ok=True,
                    sql=sql,
                    columns=columns,
                    rows=rows,
                    row_count=len(rows),
                    limit_applied=limit_applied,
                    elapsed_ms=round((time.perf_counter() - start) * 1000, 2),
                )
        except psycopg.errors.QueryCanceled:
            return QueryResult(
                ok=False,
                sql=sql,
                limit_applied=limit_applied,
                elapsed_ms=round((time.perf_counter() - start) * 1000, 2),
                error_type="timeout",
                error_message=f"Query exceeded {self.timeout_ms}ms timeout and was cancelled.",
            )
        except (
            psycopg.errors.SyntaxError,
            psycopg.errors.UndefinedColumn,
            psycopg.errors.UndefinedTable,
            psycopg.errors.InvalidTextRepresentation,
        ) as exc:
            return QueryResult(
                ok=False,
                sql=sql,
                limit_applied=limit_applied,
                elapsed_ms=round((time.perf_counter() - start) * 1000, 2),
                error_type="syntax",
                error_message=str(exc).strip(),
            )
        except psycopg.Error as exc:
            return QueryResult(
                ok=False,
                sql=sql,
                limit_applied=limit_applied,
                elapsed_ms=round((time.perf_counter() - start) * 1000, 2),
                error_type="database",
                error_message=str(exc).strip(),
            )

    def health_check(self) -> bool:
        """Verify read-only warehouse connectivity."""
        res = self.execute("SELECT 1 AS ok")
        return res.ok and res.row_count == 1
