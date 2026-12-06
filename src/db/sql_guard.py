"""AST-based read-only SQL validator and guardrail enforcement."""

from __future__ import annotations

import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp


class SQLSafetyError(ValueError):
    """Raised when a SQL query violates read-only or safety policies."""


_BLOCKED_AST_TYPES: tuple[type[exp.Expression], ...] = tuple(
    cls
    for cls in (
        getattr(exp, "Insert", None),
        getattr(exp, "Update", None),
        getattr(exp, "Delete", None),
        getattr(exp, "Drop", None),
        getattr(exp, "Create", None),
        getattr(exp, "Alter", None),
        getattr(exp, "Merge", None),
        getattr(exp, "Command", None),
        getattr(exp, "Copy", None),
        getattr(exp, "Attach", None),
        getattr(exp, "Detach", None),
        getattr(exp, "Pragma", None),
        getattr(exp, "Set", None),
        getattr(exp, "Use", None),
        getattr(exp, "Transaction", None),
        getattr(exp, "Commit", None),
        getattr(exp, "Rollback", None),
        getattr(exp, "Grant", None),
        getattr(exp, "Revoke", None),
        getattr(exp, "Into", None),
        getattr(exp, "Export", None),
        getattr(exp, "LoadData", None),
    )
    if cls is not None
)

_BLOCKED_FUNCTIONS: frozenset[str] = frozenset(
    {
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "read_json",
        "read_json_auto",
        "read_text",
        "read_blob",
        "glob",
        "parquet_scan",
        "iceberg_scan",
        "delta_scan",
        "http_get",
        "http_post",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "pg_sleep",
        "dblink",
        "dblink_exec",
        "lo_import",
        "lo_export",
        "copy_to",
        "getenv",
        "current_setting",
        "duckdb_secrets",
        "duckdb_settings",
        "duckdb_extensions",
        "pragma_table_info",
    }
)

_BLOCKED_TABLES_OR_SCHEMAS: frozenset[str] = frozenset(
    {
        "information_schema",
        "pg_catalog",
        "sqlite_master",
        "sqlite_schema",
        "duckdb_secrets",
        "duckdb_settings",
        "duckdb_extensions",
        "pg_shadow",
        "pg_authid",
    }
)

_BLOCKED_RAW_KEYWORDS = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|REPLACE|MERGE|"
    r"ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|GRANT|REVOKE|CALL|EXEC|EXECUTE|"
    r"VACUUM|REINDEX|CLUSTER|LOAD|INSTALL)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ValidatedSQL:
    """Result of validating and normalizing a read-only SQL query."""

    original_sql: str
    safe_sql: str
    enforced_limit: int


def validate_sql(
    sql: str,
    *,
    dialect: str = "duckdb",
    max_rows: int = 100,
) -> ValidatedSQL:
    """Validate that `sql` is a single read-only SELECT/WITH statement and cap row output.

    Raises:
        SQLSafetyError: If the query is empty, multi-statement, mutating, uses
            blocked functions/tables, or cannot be safely parsed.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise SQLSafetyError("SQL query is empty.")

    cleaned = sql.strip()
    # Strip optional markdown code fences if an LLM accidentally emits them
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    # Allow a single trailing semicolon, reject multiple statements
    cleaned = cleaned.rstrip(";").strip()
    if not cleaned:
        raise SQLSafetyError("SQL query is empty after stripping delimiters.")
    if len(cleaned) > 4000:
        raise SQLSafetyError("SQL query exceeds maximum allowed length (4000 chars).")

    # Fast lexical guard before AST parsing
    if _BLOCKED_RAW_KEYWORDS.search(cleaned):
        raise SQLSafetyError("Blocked non-read-only SQL keyword detected.")

    try:
        statements = sqlglot.parse(cleaned, read=dialect)
    except Exception as exc:
        raise SQLSafetyError(f"Failed to parse SQL safely: {exc}") from exc

    if len(statements) != 1 or statements[0] is None:
        raise SQLSafetyError("Only a single SQL SELECT statement is permitted.")

    root = statements[0]
    if not isinstance(root, (exp.Select, exp.Union, exp.Subquery)):
        raise SQLSafetyError(
            f"Only SELECT/WITH queries are allowed (got {type(root).__name__})."
        )

    for node in root.walk():
        if _BLOCKED_AST_TYPES and isinstance(node, _BLOCKED_AST_TYPES):
            raise SQLSafetyError(f"Blocked SQL operation: {type(node).__name__}.")

        if isinstance(node, exp.Anonymous):
            fn_name = (node.name or "").lower()
            if fn_name in _BLOCKED_FUNCTIONS:
                raise SQLSafetyError(f"Blocked SQL function: {fn_name}.")

        if isinstance(node, exp.Func):
            fn_name = node.sql_name().lower()
            if fn_name in _BLOCKED_FUNCTIONS:
                raise SQLSafetyError(f"Blocked SQL function: {fn_name}.")

        if isinstance(node, exp.Table):
            table_name = (node.name or "").lower()
            schema_name = (node.db or "").lower()
            if (
                table_name in _BLOCKED_TABLES_OR_SCHEMAS
                or schema_name in _BLOCKED_TABLES_OR_SCHEMAS
                or table_name.startswith(("duckdb_", "pg_"))
            ):
                raise SQLSafetyError(f"Access to system table '{node.sql()}' is blocked.")

    # Normalize query and enforce row limit safely
    normalized = root.sql(dialect=dialect)
    existing_limit = root.args.get("limit")
    if isinstance(existing_limit, exp.Limit) and isinstance(existing_limit.expression, exp.Literal):
        try:
            requested = int(existing_limit.expression.this)
            effective_limit = min(max(requested, 1), max_rows)
            if requested <= max_rows:
                return ValidatedSQL(
                    original_sql=sql,
                    safe_sql=normalized,
                    enforced_limit=effective_limit,
                )
        except ValueError:
            pass

    capped_sql = f"SELECT * FROM ({normalized}) AS _ro_subquery LIMIT {max_rows}"
    return ValidatedSQL(
        original_sql=sql,
        safe_sql=capped_sql,
        enforced_limit=max_rows,
    )
