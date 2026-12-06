"""Load the Olist Brazilian E-Commerce CSV dataset into DuckDB (or Postgres).

Usage:
    python scripts/load_olist.py --source auto
    python scripts/load_olist.py --source sample
    python scripts/load_olist.py --source raw --raw-dir data/raw
    python scripts/load_olist.py --download
"""

from __future__ import annotations

import argparse
import csv
import random
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import duckdb

from src.config import Settings, get_settings

OLIST_TABLES: dict[str, str] = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

# Public GitHub mirror of Olist dataset CSVs for optional --download
OLIST_GITHUB_BASE = (
    "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/"
)


def generate_sample_csvs(sample_dir: Path) -> None:
    """Create a deterministic, realistic 60-order Olist CSV subset for CI & offline dev."""
    sample_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    categories = [
        ("beleza_saude", "health_beauty", 115.0),
        ("cama_mesa_banho", "bed_bath_table", 98.0),
        ("relogios_presentes", "watches_gifts", 210.0),
        ("informatica_acessorios", "computers_accessories", 165.0),
        ("esporte_lazer", "sports_leisure", 135.0),
        ("moveis_decoracao", "furniture_decor", 190.0),
        ("moveis_escritorio", "office_furniture", 260.0),
        ("telefonia", "telephony", 145.0),
    ]

    states_cities = [
        ("SP", "sao paulo", "01310"),
        ("SP", "campinas", "13010"),
        ("RJ", "rio de janeiro", "20040"),
        ("MG", "belo horizonte", "30130"),
        ("RS", "porto alegre", "90010"),
        ("PR", "curitiba", "80010"),
        ("BA", "salvador", "40010"),
        ("PE", "recife", "50010"),
        ("DF", "brasilia", "70040"),
        ("AM", "manaus", "69005"),
    ]
    # Weight states similarly to Olist distribution (SP ~40%, RJ ~15%, MG ~12%, etc.)
    state_weights = [18, 6, 9, 7, 5, 4, 4, 3, 2, 2]

    # 1. category_translation
    with (sample_dir / "product_category_name_translation.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.writer(f)
        w.writerow(["product_category_name", "product_category_name_english"])
        for pt, en, _ in categories:
            w.writerow([pt, en])

    # 2. products (16 products, 2 per category)
    products: list[tuple[str, str, float]] = []
    with (sample_dir / "olist_products_dataset.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "product_id",
                "product_category_name",
                "product_name_lenght",
                "product_description_lenght",
                "product_photos_qty",
                "product_weight_g",
                "product_length_cm",
                "product_height_cm",
                "product_width_cm",
            ]
        )
        for idx, (pt, _, base_price) in enumerate(categories):
            for variant in range(2):
                pid = f"prod_{idx:02d}_{variant}"
                products.append((pid, pt, round(base_price * (1 + 0.15 * variant), 2)))
                w.writerow([pid, pt, 45, 320, 3, 600 + idx * 150, 25, 12, 18])

    # 3. sellers (10 sellers)
    sellers = [
        ("sel_01", "01310", "sao paulo", "SP"),
        ("sel_02", "13010", "campinas", "SP"),
        ("sel_03", "04538", "sao paulo", "SP"),
        ("sel_04", "80010", "curitiba", "PR"),
        ("sel_05", "89201", "joinville", "SC"),
        ("sel_06", "30130", "belo horizonte", "MG"),
        ("sel_07", "20040", "rio de janeiro", "RJ"),
        ("sel_08", "90010", "porto alegre", "RS"),
        ("sel_09", "01001", "sao paulo", "SP"),
        ("sel_10", "50010", "recife", "PE"),
    ]
    with (sample_dir / "olist_sellers_dataset.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.writer(f)
        w.writerow(["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"])
        w.writerows(sellers)

    # 4. customers, orders, order_items, order_payments, order_reviews (60 orders)
    customers_rows: list[list[object]] = []
    orders_rows: list[list[object]] = []
    items_rows: list[list[object]] = []
    payments_rows: list[list[object]] = []
    reviews_rows: list[list[object]] = []

    base_dt = datetime(2018, 1, 5, 10, 0, 0)

    for i in range(1, 61):
        cid = f"cust_{i:04d}"
        cuid = f"uniq_{(i - 1) % 48 + 1:04d}"  # some repeat customers
        state, city, zip_prefix = rng.choices(states_cities, weights=state_weights, k=1)[0]
        customers_rows.append([cid, cuid, zip_prefix, city, state])

        oid = f"ord_{i:04d}"
        purchase_dt = base_dt + timedelta(days=i * 3, hours=rng.randint(0, 12))
        approved_dt = purchase_dt + timedelta(hours=2)

        if i in (19, 44):
            status = "canceled"
        elif i in (58, 59):
            status = "shipped"
        elif i == 37:
            status = "unavailable"
        else:
            status = "delivered"

        # Realistic delivery days by state
        transit_days_map = {
            "SP": 7,
            "MG": 11,
            "PR": 10,
            "RS": 13,
            "RJ": 14,
            "DF": 13,
            "BA": 18,
            "PE": 19,
            "AM": 24,
        }
        est_days = transit_days_map.get(state, 14) + 3
        est_dt = purchase_dt + timedelta(days=est_days)

        carrier_dt = (
            (approved_dt + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
            if status in ("delivered", "shipped")
            else ""
        )
        # Make a few orders intentionally late (delivered after estimated date)
        actual_days = transit_days_map.get(state, 14) + (8 if i in (12, 27, 41) else 0)
        delivered_dt = (
            (purchase_dt + timedelta(days=actual_days)).strftime("%Y-%m-%d %H:%M:%S")
            if status == "delivered"
            else ""
        )

        orders_rows.append(
            [
                oid,
                cid,
                status,
                purchase_dt.strftime("%Y-%m-%d %H:%M:%S"),
                approved_dt.strftime("%Y-%m-%d %H:%M:%S"),
                carrier_dt,
                delivered_dt,
                est_dt.strftime("%Y-%m-%d %H:%M:%S"),
            ]
        )

        # 1 or 2 items per order
        num_items = 2 if i % 5 == 0 else 1
        order_total = 0.0
        for item_seq in range(1, num_items + 1):
            pid, _, price = products[(i + item_seq) % len(products)]
            sid = sellers[(i + item_seq) % len(sellers)][0]
            freight_base = 16.0 if state in ("SP", "MG", "PR") else 28.0
            if state in ("BA", "PE", "AM"):
                freight_base = 42.0
            freight = round(freight_base + (item_seq - 1) * 6.5, 2)
            order_total += price + freight
            items_rows.append(
                [
                    oid,
                    item_seq,
                    pid,
                    sid,
                    (approved_dt + timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S"),
                    price,
                    freight,
                ]
            )

        # Payments
        order_total = round(order_total, 2)
        if i % 6 == 0:
            # Split voucher + credit_card
            voucher_amt = 20.0
            rem = round(max(order_total - voucher_amt, 10.0), 2)
            payments_rows.append([oid, 1, "voucher", 1, voucher_amt])
            payments_rows.append([oid, 2, "credit_card", 3, rem])
        elif i % 4 == 0:
            payments_rows.append([oid, 1, "boleto", 1, order_total])
        elif i % 11 == 0:
            payments_rows.append([oid, 1, "debit_card", 1, order_total])
        else:
            installments = 6 if order_total >= 300 else (3 if order_total >= 150 else 1)
            payments_rows.append([oid, 1, "credit_card", installments, order_total])

        # Reviews
        if status == "canceled" or i in (12, 27, 41):
            score = 1 if i != 27 else 2
            comment = "Delivery was delayed past estimated date."
            title = "Late delivery"
        elif status == "unavailable":
            score = 1
            comment = "Order canceled due to unavailable stock."
            title = "Unavailable"
        else:
            score = 5 if i % 3 != 0 else 4
            comment = "Product arrived on time and in great condition."
            title = "Great purchase"

        reviews_rows.append(
            [
                f"rev_{i:04d}",
                oid,
                score,
                title,
                comment,
                (purchase_dt + timedelta(days=actual_days + 1)).strftime("%Y-%m-%d %H:%M:%S"),
                (purchase_dt + timedelta(days=actual_days + 2)).strftime("%Y-%m-%d %H:%M:%S"),
            ]
        )

    def _write_csv(filename: str, header: list[str], rows: list[list[object]]) -> None:
        with (sample_dir / filename).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    _write_csv(
        "olist_customers_dataset.csv",
        ["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_city", "customer_state"],
        customers_rows,
    )
    _write_csv(
        "olist_orders_dataset.csv",
        [
            "order_id",
            "customer_id",
            "order_status",
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
        orders_rows,
    )
    _write_csv(
        "olist_order_items_dataset.csv",
        ["order_id", "order_item_id", "product_id", "seller_id", "shipping_limit_date", "price", "freight_value"],
        items_rows,
    )
    _write_csv(
        "olist_order_payments_dataset.csv",
        ["order_id", "payment_sequential", "payment_type", "payment_installments", "payment_value"],
        payments_rows,
    )
    _write_csv(
        "olist_order_reviews_dataset.csv",
        [
            "review_id",
            "order_id",
            "review_score",
            "review_comment_title",
            "review_comment_message",
            "review_creation_date",
            "review_answer_timestamp",
        ],
        reviews_rows,
    )


def download_olist_csvs(raw_dir: Path) -> None:
    """Download public Olist CSV files from the official Olist GitHub dataset mirror."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for filename in OLIST_TABLES.values():
        target = raw_dir / filename
        if target.exists():
            print(f"Already exists: {target}")
            continue
        url = f"{OLIST_GITHUB_BASE}{filename}"
        print(f"Downloading {url} -> {target}")
        urllib.request.urlretrieve(url, target)


def load_into_duckdb(csv_dir: Path, duckdb_path: Path) -> dict[str, int]:
    """Load Olist CSV tables into a DuckDB database file and return row counts."""
    duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    if duckdb_path.exists():
        duckdb_path.unlink()

    counts: dict[str, int] = {}
    conn = duckdb.connect(str(duckdb_path))
    try:
        for table, filename in OLIST_TABLES.items():
            csv_path = csv_dir / filename
            if not csv_path.exists():
                raise FileNotFoundError(f"Missing expected Olist CSV: {csv_path}")
            conn.execute(
                f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM read_csv_auto(?, header=true)",
                [str(csv_path)],
            )
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            counts[table] = int(count)
    finally:
        conn.close()
    return counts


def resolve_csv_dir(source: str, raw_dir: Path, sample_dir: Path) -> Path:
    """Pick CSV directory based on --source mode."""
    if source == "raw":
        return raw_dir
    if source == "sample":
        if not (sample_dir / "olist_orders_dataset.csv").exists():
            generate_sample_csvs(sample_dir)
        return sample_dir
    # auto: prefer raw if all files exist, else sample
    if all((raw_dir / fname).exists() for fname in OLIST_TABLES.values()):
        return raw_dir
    if not (sample_dir / "olist_orders_dataset.csv").exists():
        generate_sample_csvs(sample_dir)
    return sample_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Load Olist CSV dataset into DuckDB.")
    parser.add_argument(
        "--source",
        choices=["auto", "sample", "raw"],
        default="auto",
        help="Dataset source: 'raw' (data/raw), 'sample' (data/sample), or 'auto'.",
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--sample-dir", type=Path, default=Path("data/sample"))
    parser.add_argument("--download", action="store_true", help="Download full Olist CSVs into --raw-dir.")
    parser.add_argument("--db-path", type=Path, default=None, help="Override DuckDB output path.")
    args = parser.parse_args()

    settings: Settings = get_settings()
    db_path = args.db_path or settings.duckdb_path

    if args.download:
        download_olist_csvs(args.raw_dir)
        csv_dir = args.raw_dir
    else:
        csv_dir = resolve_csv_dir(args.source, args.raw_dir, args.sample_dir)

    counts = load_into_duckdb(csv_dir, db_path)
    print(f"Loaded Olist dataset from '{csv_dir}' into '{db_path}':")
    for table, count in counts.items():
        print(f"  - {table}: {count} rows")


if __name__ == "__main__":
    main()
