"""Shared pytest fixtures for isolated DB, Chroma, and offline agent tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.load_olist import generate_sample_csvs, load_into_duckdb
from src.agent.graph import RetailInsightsGraph
from src.config import Settings
from src.db.connection import ReadOnlyDatabase
from src.rag.embeddings import DeterministicLocalEmbeddings
from src.rag.vector_store import ChromaVectorStore


@pytest.fixture()
def isolated_settings(tmp_path: Path) -> Settings:
    """Create isolated DuckDB, Chroma, and JSONL trace paths per test."""
    sample_dir = tmp_path / "sample"
    db_path = tmp_path / "olist.duckdb"
    generate_sample_csvs(sample_dir)
    load_into_duckdb(sample_dir, db_path)

    return Settings(
        GEMINI_API_KEY="",
        DB_BACKEND="duckdb",
        DUCKDB_PATH=db_path,
        CHROMA_PERSIST_DIR=tmp_path / "chroma",
        DOCS_DIR=Path("docs"),
        TRACE_LOG_PATH=tmp_path / "logs" / "agent_traces.jsonl",
        OFFLINE_MODE=True,
        MAX_AGENT_LOOPS=2,
    )


@pytest.fixture()
def offline_graph(isolated_settings: Settings) -> RetailInsightsGraph:
    """Return a RetailInsightsGraph wired with isolated DuckDB and local Chroma."""
    db = ReadOnlyDatabase(isolated_settings)
    store = ChromaVectorStore(isolated_settings, embedder=DeterministicLocalEmbeddings())
    store.ensure_indexed()
    return RetailInsightsGraph(
        isolated_settings,
        db=db,
        vector_store=store,
        force_offline=True,
    )
