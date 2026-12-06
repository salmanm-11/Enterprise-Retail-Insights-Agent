"""Schema inspection helpers for the SQL Agent."""

from __future__ import annotations

from src.db.connection import ReadOnlyDatabase

OLIST_JOIN_HINTS = """Join Relationships:
- orders.customer_id = customers.customer_id
- order_items.order_id = orders.order_id
- order_items.product_id = products.product_id
- order_items.seller_id = sellers.seller_id
- order_payments.order_id = orders.order_id
- order_reviews.order_id = orders.order_id
- products.product_category_name = category_translation.product_category_name
"""

ALLOWED_TABLES: tuple[str, ...] = (
    "orders",
    "order_items",
    "order_payments",
    "order_reviews",
    "customers",
    "sellers",
    "products",
    "category_translation",
)


def get_schema_summary(db: ReadOnlyDatabase) -> str:
    """Return a compact, LLM-friendly schema summary of Olist tables."""
    lines: list[str] = [f"Database Dialect: {db.dialect}", "Tables:"]

    for table in ALLOWED_TABLES:
        try:
            # Query table column metadata safely via standard LIMIT 0 SELECT
            col_res = db.execute(f"SELECT * FROM {table} LIMIT 0")
            count_res = db.execute(f"SELECT COUNT(*) AS n FROM {table}")
            row_count = count_res.rows[0]["n"] if count_res.rows else 0
            cols = ", ".join(col_res.columns)
            lines.append(f"- {table} ({row_count} rows): {cols}")
        except Exception:
            continue

    lines.append("")
    lines.append(OLIST_JOIN_HINTS.strip())
    return "\n".join(lines)
