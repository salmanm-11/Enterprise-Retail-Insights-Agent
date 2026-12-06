"""Read-only database execution layer (DuckDB default, optional Postgres)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

from src.config import Settings, get_settings
from src.db.sql_guard import SQLSafetyError, validate_sql
from src.logging_utils import redact_text


@dataclass(frozen=True)
class QueryResult:
    """Structured output of a read-only SQL query."""

    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    executed_sql: str
    latency_ms: float


class ReadOnlyDatabase:
    """Executes validated read-only SQL queries against DuckDB or Postgres."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @property
    def dialect(self) -> str:
        return "postgres" if self.settings.db_backend == "postgres" else "duckdb"

    def health_check(self) -> dict[str, Any]:
        """Verify database availability without modifying state."""
        try:
            res = self.execute("SELECT 1 AS ok")
            return {
                "status": "ok",
                "backend": self.settings.db_backend,
                "ok": bool(res.rows and res.rows[0].get("ok") == 1),
            }
        except Exception as exc:
            return {
                "status": "error",
                "backend": self.settings.db_backend,
                "error": redact_text(str(exc), self.settings.known_secrets()),
            }

    def execute(self, sql: str, *, max_rows: int | None = None) -> QueryResult:
        """Validate `sql` as strictly read-only and execute it."""
        limit = max_rows or self.settings.max_sql_rows
        validated = validate_sql(sql, dialect=self.dialect, max_rows=limit)
        start = time.perf_counter()

        if self.settings.db_backend == "postgres":
            columns, rows = self._execute_postgres(validated.safe_sql)
        else:
            columns, rows = self._execute_duckdb(validated.safe_sql)

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return QueryResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            executed_sql=validated.safe_sql,
            latency_ms=latency_ms,
        )

    def _execute_duckdb(self, safe_sql: str) -> tuple[list[str], list[dict[str, Any]]]:
        db_path = Path(self.settings.duckdb_path)
        if not db_path.exists():
            raise FileNotFoundError(
                f"DuckDB database not found at '{db_path}'. Run scripts/load_olist.py first."
            )

        conn = duckdb.connect(str(db_path), read_only=True)
        try:
            cursor = conn.execute(safe_sql)
            columns = [desc[0] for desc in (cursor.description or [])]
            raw_rows = cursor.fetchall()
            rows = [dict(zip(columns, row)) for row in raw_rows]
            return columns, rows
        except SQLSafetyError:
            raise
        except Exception as exc:
            safe_msg = redact_text(str(exc), self.settings.known_secrets())
            raise RuntimeError(f"DuckDB query failed: {safe_msg}") from exc
        finally:
            conn.close()

    def _execute_postgres(self, safe_sql: str) -> tuple[list[str], list[dict[str, Any]]]:
        dsn = self.settings.database_url.get_secret_value().strip()
        if not dsn:
            raise ValueError("DATABASE_URL must be configured when DB_BACKEND=postgres.")

        try:
            import psycopg
        except ImportError as exc:
            raise ImportError(
                "psycopg is required for Postgres backend. Install with `pip install psycopg[binary]`."
            ) from exc

        timeout_ms = int(self.settings.sql_timeout_seconds * 1000)
        options = f"-c default_transaction_read_only=on -c statement_timeout={timeout_ms}"
        try:
            with psycopg.connect(dsn, options=options) as conn, conn.cursor() as cur:
                cur.execute(safe_sql)
                columns = [desc.name for desc in (cur.description or [])]
                raw_rows = cur.fetchall()
                rows = [dict(zip(columns, row)) for row in raw_rows]
                return columns, rows
        except Exception as exc:
            safe_msg = redact_text(str(exc), self.settings.known_secrets())
            raise RuntimeError(f"Postgres query failed: {safe_msg}") from exc
