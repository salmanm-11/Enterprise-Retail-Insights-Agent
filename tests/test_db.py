"""Step 2 tests: Olist CSV loading, schema inspection, and read-only SQL execution."""

from __future__ import annotations

from pathlib import Path

from scripts.load_olist import OLIST_TABLES, generate_sample_csvs, load_into_duckdb
from src.config import Settings
from src.db.connection import ReadOnlyDatabase
from src.db.schema import get_schema_summary


def test_load_sample_olist_and_query(tmp_path: Path) -> None:
    sample_dir = tmp_path / "sample"
    db_path = tmp_path / "test_olist.duckdb"
    generate_sample_csvs(sample_dir)

    counts = load_into_duckdb(sample_dir, db_path)
    assert set(counts.keys()) == set(OLIST_TABLES.keys())
    assert counts["orders"] == 60
    assert counts["customers"] == 60
    assert counts["order_items"] >= 60

    settings = Settings(DB_BACKEND="duckdb", DUCKDB_PATH=db_path, MAX_SQL_ROWS=10)
    db = ReadOnlyDatabase(settings)

    health = db.health_check()
    assert health["status"] == "ok"
    assert health["ok"] is True

    # Aggregate query joining orders, customers, and order_items
    res = db.execute(
        """
        SELECT c.customer_state, COUNT(DISTINCT o.order_id) AS order_count,
               ROUND(SUM(oi.price), 2) AS total_revenue
        FROM orders o
        JOIN customers c ON o.customer_id = c.customer_id
        JOIN order_items oi ON o.order_id = oi.order_id
        GROUP BY c.customer_state
        ORDER BY order_count DESC
        """
    )
    assert res.row_count > 0
    assert res.row_count <= 10
    assert res.columns == ["customer_state", "order_count", "total_revenue"]
    assert res.rows[0]["customer_state"] == "SP"


def test_schema_summary_contains_all_tables(tmp_path: Path) -> None:
    sample_dir = tmp_path / "sample"
    db_path = tmp_path / "schema_olist.duckdb"
    generate_sample_csvs(sample_dir)
    load_into_duckdb(sample_dir, db_path)

    db = ReadOnlyDatabase(Settings(DB_BACKEND="duckdb", DUCKDB_PATH=db_path))
    summary = get_schema_summary(db)
    for table in OLIST_TABLES:
        assert table in summary
    assert "orders.customer_id = customers.customer_id" in summary


def test_row_limit_is_enforced(tmp_path: Path) -> None:
    sample_dir = tmp_path / "sample"
    db_path = tmp_path / "limit_olist.duckdb"
    generate_sample_csvs(sample_dir)
    load_into_duckdb(sample_dir, db_path)

    db = ReadOnlyDatabase(Settings(DB_BACKEND="duckdb", DUCKDB_PATH=db_path, MAX_SQL_ROWS=5))
    # Even if user asks for LIMIT 50, validator caps at MAX_SQL_ROWS=5
    res = db.execute("SELECT order_id FROM orders LIMIT 50")
    assert res.row_count == 5
