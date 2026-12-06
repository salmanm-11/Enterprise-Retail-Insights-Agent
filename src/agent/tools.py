"""Tool definitions and safe execution wrappers for LangGraph nodes."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from src.config import Settings
from src.db.connection import ReadOnlyDatabase
from src.db.schema import get_schema_summary
from src.db.sql_guard import SQLSafetyError
from src.logging_utils import redact_text
from src.rag.vector_store import ChromaVectorStore


class AgentToolkit:
    """Binds read-only SQL and sanitized RAG search tools for agent tool calling."""

    def __init__(
        self,
        settings: Settings,
        db: ReadOnlyDatabase,
        vector_store: ChromaVectorStore,
    ) -> None:
        self.settings = settings
        self.db = db
        self.vector_store = vector_store
        self._schema_cache: str | None = None

    def inspect_database_schema(self) -> str:
        """Return schema summary of the Olist retail database."""
        if self._schema_cache is None:
            self._schema_cache = get_schema_summary(self.db)
        return self._schema_cache

    def search_business_docs(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        """Search retail policies and regional reports, returning top-k sanitized chunks."""
        k = max(1, min(int(top_k), 10))
        hits = self.vector_store.search(query, top_k=k)
        return [asdict(hit) for hit in hits]

    def run_readonly_sql(self, sql: str) -> dict[str, Any]:
        """Validate and run a read-only SELECT/WITH SQL query against the Olist database."""
        try:
            result = self.db.execute(sql)
            return {
                "ok": True,
                "columns": result.columns,
                "rows": result.rows,
                "row_count": result.row_count,
                "executed_sql": result.executed_sql,
                "latency_ms": result.latency_ms,
                "error": None,
            }
        except SQLSafetyError as exc:
            return {
                "ok": False,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "executed_sql": sql,
                "latency_ms": 0.0,
                "error": f"SQLSafetyError: {exc}",
            }
        except Exception as exc:
            safe_err = redact_text(str(exc), self.settings.known_secrets())
            return {
                "ok": False,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "executed_sql": sql,
                "latency_ms": 0.0,
                "error": safe_err,
            }
