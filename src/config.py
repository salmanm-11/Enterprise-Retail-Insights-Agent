"""Application configuration with secret-safe handling."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Gemini API
    gemini_api_key: SecretStr = Field(default=SecretStr(""), alias="GEMINI_API_KEY")
    gemini_chat_model: str = Field(
        default="gemini-3.5-flash-lite", alias="GEMINI_CHAT_MODEL"
    )
    gemini_embedding_model: str = Field(
        default="gemini-embedding-001", alias="GEMINI_EMBEDDING_MODEL"
    )

    # Structured DB
    db_backend: Literal["duckdb", "postgres"] = Field(default="duckdb", alias="DB_BACKEND")
    duckdb_path: Path = Field(default=Path("data/olist.duckdb"), alias="DUCKDB_PATH")
    database_url: SecretStr = Field(default=SecretStr(""), alias="DATABASE_URL")

    # Vector Store
    vector_backend: Literal["chroma", "pgvector"] = Field(
        default="chroma", alias="VECTOR_BACKEND"
    )
    chroma_persist_dir: Path = Field(default=Path("data/chroma"), alias="CHROMA_PERSIST_DIR")
    chroma_collection: str = Field(default="retail_docs", alias="CHROMA_COLLECTION")

    # RAG & Agent Behavior
    docs_dir: Path = Field(default=Path("docs"), alias="DOCS_DIR")
    top_k_results: int = Field(default=4, ge=1, le=20, alias="TOP_K_RESULTS")
    max_sql_rows: int = Field(default=100, ge=1, le=1000, alias="MAX_SQL_ROWS")
    sql_timeout_seconds: int = Field(default=10, ge=1, le=60, alias="SQL_TIMEOUT_SECONDS")
    max_agent_loops: int = Field(default=2, ge=1, le=5, alias="MAX_AGENT_LOOPS")
    offline_mode: bool = Field(default=False, alias="OFFLINE_MODE")

    # Logging & API
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    trace_log_path: Path = Field(
        default=Path("logs/agent_traces.jsonl"), alias="TRACE_LOG_PATH"
    )
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    api_base_url: str = Field(default="http://localhost:8000", alias="API_BASE_URL")

    def has_gemini_key(self) -> bool:
        """Return True if a non-placeholder Gemini API key is configured."""
        raw = self.gemini_api_key.get_secret_value().strip()
        return bool(raw) and raw != "your_gemini_api_key_here"

    def known_secrets(self) -> list[str]:
        """Return non-empty secret strings for log/output redaction."""
        secrets: list[str] = []
        for secret in (self.gemini_api_key, self.database_url):
            val = secret.get_secret_value().strip()
            if val and val != "your_gemini_api_key_here":
                secrets.append(val)
        return secrets

    def safe_summary(self) -> dict[str, object]:
        """Return a redacted configuration summary safe for logs and /health."""
        return {
            "db_backend": self.db_backend,
            "duckdb_path": str(self.duckdb_path),
            "database_url_configured": bool(self.database_url.get_secret_value().strip()),
            "vector_backend": self.vector_backend,
            "chroma_persist_dir": str(self.chroma_persist_dir),
            "gemini_configured": self.has_gemini_key(),
            "gemini_chat_model": self.gemini_chat_model,
            "gemini_embedding_model": self.gemini_embedding_model,
            "offline_mode": self.offline_mode,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
