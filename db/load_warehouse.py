"""Build star-schema warehouse tables and KPI views in DuckDB and/or PostgreSQL.

Usage:
    python db/load_warehouse.py --backend duckdb
    python db/load_warehouse.py --backend duckdb --verify
    python db/load_warehouse.py --backend postgres
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import duckdb
import pandas as pd
import psycopg
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
CLEAN_PARQUET = ROOT / "data" / "processed" / "clean_lines.parquet"
DEFAULT_DUCKDB = ROOT / "data" / "retail_readonly.duckdb"
KPI_VIEWS_SQL = ROOT / "db" / "kpi_views.sql"
INIT_READONLY_SQL = ROOT / "db" / "init_readonly.sql"


def build_star_schema(clean_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Derive fact_sales, fact_cancellations, dim_customers, and dim_products."""
    sales_raw = clean_df[clean_df["line_type"] == "sale"].copy()
    cancels_raw = clean_df[clean_df["line_type"] == "cancel"].copy()

    sales_raw["order_date"] = sales_raw["line_time"].dt.date
    cancels_raw["order_date"] = cancels_raw["line_time"].dt.date

    fact_sales = pd.DataFrame(
        {
            "line_id": range(1, len(sales_raw) + 1),
            "invoice": sales_raw["invoice"].to_numpy(),
            "line_time": sales_raw["line_time"].to_numpy(),
            "order_date": sales_raw["order_date"].to_numpy(),
            "order_month": sales_raw["order_month"].to_numpy(),
            "stock_code": sales_raw["stock_code"].to_numpy(),
            "description": sales_raw["description"].to_numpy(),
            "quantity": sales_raw["quantity"].astype("int64").to_numpy(),
            "unit_price": sales_raw["price"].astype("float64").to_numpy(),
            "revenue": sales_raw["revenue"].astype("float64").to_numpy(),
            "buyer_id": sales_raw["buyer_id"].astype("Int64"),
            "country": sales_raw["country"].to_numpy(),
            "no_buyer": sales_raw["no_buyer"].astype(bool).to_numpy(),
            "repeat_line": sales_raw["repeat_line"].astype(bool).to_numpy(),
            "is_partial_month": (sales_raw["order_month"] == "2011-12").to_numpy(),
        }
    )

    # Identify same-day reversals: cancellation matching an earlier sale line on the same
    # day by the same buyer for the same stock_code and exact quantity.
    sales_keys = sales_raw.loc[
        ~sales_raw["no_buyer"], ["buyer_id", "stock_code", "quantity", "order_date", "line_time"]
    ].rename(columns={"line_time": "sale_time"})
    cancels_indexed = cancels_raw.reset_index(drop=True).copy()
    cancels_indexed["cancel_row_idx"] = cancels_indexed.index
    cancels_indexed["match_qty"] = -cancels_indexed["quantity"]

    merged_reversals = cancels_indexed.loc[
        ~cancels_indexed["no_buyer"],
        ["cancel_row_idx", "buyer_id", "stock_code", "match_qty", "order_date", "line_time"],
    ].merge(
        sales_keys,
        left_on=["buyer_id", "stock_code", "match_qty", "order_date"],
        right_on=["buyer_id", "stock_code", "quantity", "order_date"],
        how="inner",
    )
    matched_idx = set(
        merged_reversals.loc[
            merged_reversals["sale_time"] <= merged_reversals["line_time"], "cancel_row_idx"
        ].tolist()
    )

    fact_cancellations = pd.DataFrame(
        {
            "line_id": range(1, len(cancels_raw) + 1),
            "invoice": cancels_raw["invoice"].to_numpy(),
            "line_time": cancels_raw["line_time"].to_numpy(),
            "order_date": cancels_raw["order_date"].to_numpy(),
            "order_month": cancels_raw["order_month"].to_numpy(),
            "stock_code": cancels_raw["stock_code"].to_numpy(),
            "description": cancels_raw["description"].to_numpy(),
            "quantity": cancels_raw["quantity"].astype("int64").to_numpy(),
            "unit_price": cancels_raw["price"].astype("float64").to_numpy(),
            "cancelled_value": (-cancels_raw["revenue"]).astype("float64").to_numpy(),
            "buyer_id": cancels_raw["buyer_id"].astype("Int64"),
            "country": cancels_raw["country"].to_numpy(),
            "no_buyer": cancels_raw["no_buyer"].astype(bool).to_numpy(),
            "is_same_day_reversal": [
                idx in matched_idx for idx in range(len(cancels_raw))
            ],
            "is_partial_month": (cancels_raw["order_month"] == "2011-12").to_numpy(),
        }
    )

    # dim_customers: buyers with at least one sale line, order = distinct sale invoice.
    buyer_sales = sales_raw.loc[~sales_raw["no_buyer"]].copy()
    orders = (
        buyer_sales.groupby(["buyer_id", "invoice"], as_index=False)
        .agg(
            order_time=("line_time", "min"),
            order_date=("order_date", "min"),
            order_month=("order_month", "min"),
            country=("country", "first"),
            order_revenue=("revenue", "sum"),
        )
        .sort_values(["buyer_id", "order_time", "invoice"])
        .reset_index(drop=True)
    )
    orders["order_rank"] = orders.groupby("buyer_id").cumcount() + 1

    first_orders = orders[orders["order_rank"] == 1].set_index("buyer_id")
    later_orders = (
        orders.join(first_orders[["order_date"]].rename(columns={"order_date": "first_date"}), on="buyer_id")
        .loc[lambda d: d["order_date"] > d["first_date"]]
        .groupby("buyer_id", as_index=True)
        .agg(next_order_date=("order_date", "min"))
    )
    buyer_agg = orders.groupby("buyer_id").agg(
        last_order_time=("order_time", "max"),
        last_order_date=("order_date", "max"),
        total_orders=("invoice", "size"),
        total_revenue=("order_revenue", "sum"),
    )

    dim_customers = buyer_agg.join(
        first_orders[["country", "order_time", "order_date", "order_month", "order_revenue"]].rename(
            columns={
                "order_time": "first_order_time",
                "order_date": "first_order_date",
                "order_month": "first_order_month",
                "order_revenue": "first_order_value",
            }
        )
    )
    dim_customers = dim_customers.join(later_orders)

    delta_days = (
        pd.to_datetime(dim_customers["next_order_date"])
        - pd.to_datetime(dim_customers["first_order_date"])
    ).dt.days
    dim_customers["days_to_second_order"] = delta_days.astype("float64")
    dim_customers["returned_within_90d"] = delta_days.notna() & (delta_days <= 90)
    dim_customers["is_dec2009_existing"] = dim_customers["first_order_month"] == "2009-12"
    dim_customers["eligible_90d_cohort"] = dim_customers["first_order_month"].between(
        "2010-01", "2011-08"
    )

    dim_customers = dim_customers.reset_index()[
        [
            "buyer_id",
            "country",
            "first_order_time",
            "first_order_date",
            "first_order_month",
            "last_order_time",
            "last_order_date",
            "total_orders",
            "total_revenue",
            "first_order_value",
            "is_dec2009_existing",
            "eligible_90d_cohort",
            "days_to_second_order",
            "returned_within_90d",
        ]
    ]
    dim_customers["buyer_id"] = dim_customers["buyer_id"].astype("int64")
    dim_customers["total_orders"] = dim_customers["total_orders"].astype("int64")

    # dim_products: distinct stock codes appearing in sales or cancellations.
    prod_lines = pd.concat(
        [
            sales_raw[["stock_code", "description", "price", "quantity", "revenue"]].assign(
                cancelled_value=0.0
            ),
            cancels_raw[["stock_code", "description", "price"]].assign(
                quantity=0,
                revenue=0.0,
                cancelled_value=-cancels_raw["revenue"],
            ),
        ],
        ignore_index=True,
    )
    desc_mode = (
        prod_lines.dropna(subset=["description"])
        .groupby(["stock_code", "description"])
        .size()
        .reset_index(name="cnt")
        .sort_values(["stock_code", "cnt", "description"], ascending=[True, False, True])
        .drop_duplicates(subset=["stock_code"])
        .set_index("stock_code")["description"]
    )
    dim_products = (
        prod_lines.groupby("stock_code", as_index=False)
        .agg(
            median_unit_price=("price", "median"),
            total_units_sold=("quantity", "sum"),
            total_sales_revenue=("revenue", "sum"),
            total_cancelled_value=("cancelled_value", "sum"),
        )
    )
    dim_products["description"] = dim_products["stock_code"].map(desc_mode)
    dim_products = dim_products[
        [
            "stock_code",
            "description",
            "median_unit_price",
            "total_units_sold",
            "total_sales_revenue",
            "total_cancelled_value",
        ]
    ]

    return {
        "fact_sales": fact_sales,
        "fact_cancellations": fact_cancellations,
        "dim_customers": dim_customers,
        "dim_products": dim_products,
    }


def load_duckdb(tables: dict[str, pd.DataFrame], db_path: Path) -> None:
    """Write star-schema tables and KPI views into DuckDB, then verify read-only open."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    try:
        for name, df in tables.items():
            con.register(f"_tmp_{name}", df)
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM _tmp_{name}")
            con.unregister(f"_tmp_{name}")
        con.execute(KPI_VIEWS_SQL.read_text(encoding="utf-8"))
    finally:
        con.close()

    ro_con = duckdb.connect(str(db_path), read_only=True)
    try:
        for view_name in (
            "v_monthly_revenue",
            "v_cohort_90d_retention",
            "v_buyer_rfm",
            "v_rfm_segments",
            "v_cancellations_monthly",
        ):
            cnt = ro_con.execute(f"SELECT COUNT(*) FROM {view_name}").fetchone()[0]
            print(f"DuckDB {view_name}: {cnt:,} rows")
    finally:
        ro_con.close()
    print(f"Saved DuckDB warehouse: {db_path} ({db_path.stat().st_size / 1e6:.1f} MB)")


def load_postgres(tables: dict[str, pd.DataFrame]) -> None:
    """Load star-schema tables into PostgreSQL via COPY and apply KPI views + readonly role."""
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    dbname = os.getenv("POSTGRES_DB", "retail_warehouse")
    user = os.getenv("POSTGRES_ADMIN_USER", "postgres")
    password = os.getenv("POSTGRES_ADMIN_PASSWORD", "postgres")
    dsn = f"host={host} port={port} dbname={dbname} user={user} password={password}"

    ddl = """
    DROP VIEW IF EXISTS v_cancellations_monthly, v_rfm_segments, v_buyer_rfm,
        v_cohort_90d_retention, v_monthly_revenue CASCADE;
    DROP TABLE IF EXISTS fact_sales, fact_cancellations, dim_customers, dim_products CASCADE;

    CREATE TABLE fact_sales (
        line_id BIGINT PRIMARY KEY,
        invoice TEXT NOT NULL,
        line_time TIMESTAMP NOT NULL,
        order_date DATE NOT NULL,
        order_month TEXT NOT NULL,
        stock_code TEXT NOT NULL,
        description TEXT,
        quantity BIGINT NOT NULL,
        unit_price DOUBLE PRECISION NOT NULL,
        revenue DOUBLE PRECISION NOT NULL,
        buyer_id BIGINT,
        country TEXT NOT NULL,
        no_buyer BOOLEAN NOT NULL,
        repeat_line BOOLEAN NOT NULL,
        is_partial_month BOOLEAN NOT NULL
    );

    CREATE TABLE fact_cancellations (
        line_id BIGINT PRIMARY KEY,
        invoice TEXT NOT NULL,
        line_time TIMESTAMP NOT NULL,
        order_date DATE NOT NULL,
        order_month TEXT NOT NULL,
        stock_code TEXT NOT NULL,
        description TEXT,
        quantity BIGINT NOT NULL,
        unit_price DOUBLE PRECISION NOT NULL,
        cancelled_value DOUBLE PRECISION NOT NULL,
        buyer_id BIGINT,
        country TEXT NOT NULL,
        no_buyer BOOLEAN NOT NULL,
        is_same_day_reversal BOOLEAN NOT NULL,
        is_partial_month BOOLEAN NOT NULL
    );

    CREATE TABLE dim_customers (
        buyer_id BIGINT PRIMARY KEY,
        country TEXT NOT NULL,
        first_order_time TIMESTAMP NOT NULL,
        first_order_date DATE NOT NULL,
        first_order_month TEXT NOT NULL,
        last_order_time TIMESTAMP NOT NULL,
        last_order_date DATE NOT NULL,
        total_orders BIGINT NOT NULL,
        total_revenue DOUBLE PRECISION NOT NULL,
        first_order_value DOUBLE PRECISION NOT NULL,
        is_dec2009_existing BOOLEAN NOT NULL,
        eligible_90d_cohort BOOLEAN NOT NULL,
        days_to_second_order DOUBLE PRECISION,
        returned_within_90d BOOLEAN NOT NULL
    );

    CREATE TABLE dim_products (
        stock_code TEXT PRIMARY KEY,
        description TEXT,
        median_unit_price DOUBLE PRECISION NOT NULL,
        total_units_sold BIGINT NOT NULL,
        total_sales_revenue DOUBLE PRECISION NOT NULL,
        total_cancelled_value DOUBLE PRECISION NOT NULL
    );
    """

    indexes = """
    CREATE INDEX idx_fact_sales_month ON fact_sales (order_month);
    CREATE INDEX idx_fact_sales_buyer_item ON fact_sales (buyer_id, stock_code);
    CREATE INDEX idx_fact_sales_invoice ON fact_sales (invoice);
    CREATE INDEX idx_fact_cancels_month ON fact_cancellations (order_month);
    CREATE INDEX idx_fact_cancels_buyer ON fact_cancellations (buyer_id);
    ANALYZE;
    """

    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(ddl)
            for name, df in tables.items():
                cols = ", ".join(df.columns)
                copy_sql = f"COPY {name} ({cols}) FROM STDIN"
                with cur.copy(copy_sql) as copy:
                    for row in df.itertuples(index=False, name=None):
                        cleaned = tuple(None if pd.isna(v) else v for v in row)
                        copy.write_row(cleaned)
                print(f"PostgreSQL loaded {name}: {len(df):,} rows")
            cur.execute(indexes)
            cur.execute(KPI_VIEWS_SQL.read_text(encoding="utf-8"))
            cur.execute(INIT_READONLY_SQL.read_text(encoding="utf-8"))
        conn.commit()
    print("PostgreSQL warehouse, KPI views, and analyst_readonly role configured.")


def verify_against_pandas(clean_df: pd.DataFrame, db_path: Path) -> None:
    """Reconcile DuckDB warehouse tables and KPI views against raw pandas calculations."""
    sales = clean_df[clean_df["line_type"] == "sale"]
    cancels = clean_df[clean_df["line_type"] == "cancel"]

    pd_sales_rows = len(sales)
    pd_sales_rev = float(sales["revenue"].sum())
    pd_buyers = int(sales["buyer_id"].nunique())
    pd_orders = int(sales.loc[~sales["no_buyer"], "invoice"].nunique())
    pd_cancel_rows = len(cancels)
    pd_cancel_val = float(-cancels["revenue"].sum())

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        db_sales_rows, db_sales_rev = con.execute(
            "SELECT COUNT(*), SUM(revenue) FROM fact_sales"
        ).fetchone()
        db_buyers, db_orders = con.execute(
            "SELECT COUNT(*), SUM(total_orders) FROM dim_customers"
        ).fetchone()
        db_cancel_rows, db_cancel_val = con.execute(
            "SELECT COUNT(*), SUM(cancelled_value) FROM fact_cancellations"
        ).fetchone()

        assert db_sales_rows == pd_sales_rows, f"sales rows {db_sales_rows} != {pd_sales_rows}"
        assert abs(db_sales_rev - pd_sales_rev) < 0.01, f"sales rev {db_sales_rev} != {pd_sales_rev}"
        assert db_buyers == pd_buyers, f"buyers {db_buyers} != {pd_buyers}"
        assert db_orders == pd_orders, f"orders {db_orders} != {pd_orders}"
        assert db_cancel_rows == pd_cancel_rows, f"cancels {db_cancel_rows} != {pd_cancel_rows}"
        assert abs(db_cancel_val - pd_cancel_val) < 0.01, (
            f"cancel val {db_cancel_val} != {pd_cancel_val}"
        )

        cohort_row = con.execute(
            """
            SELECT
                SUM(cohort_buyers) AS buyers,
                SUM(returned_90d_buyers) AS returned,
                ROUND(100.0 * SUM(returned_90d_buyers) / SUM(cohort_buyers), 1) AS rate_pct
            FROM v_cohort_90d_retention
            WHERE eligible_90d_cohort
            """
        ).fetchone()
        rfm_rows = con.execute(
            "SELECT segment, buyers, buyer_share_pct, total_revenue, revenue_share_pct "
            "FROM v_rfm_segments ORDER BY total_revenue DESC"
        ).fetchall()
        rev_row = con.execute(
            """
            SELECT
                SUM(cancel_lines) AS lines,
                SUM(same_day_reversal_lines) AS rev_lines,
                SUM(cancelled_value) AS total_val,
                SUM(same_day_reversal_value) AS rev_val,
                ROUND(100.0 * SUM(same_day_reversal_value) / SUM(cancelled_value), 1) AS rev_pct
            FROM v_cancellations_monthly
            """
        ).fetchone()
    finally:
        con.close()

    assert cohort_row[0] == 4273 and cohort_row[1] == 1740, f"cohort mismatch: {cohort_row}"
    assert float(rev_row[4]) == 47.3, f"same-day reversal pct mismatch: {rev_row}"
    seg_map = {row[0]: row for row in rfm_rows}
    assert seg_map["Champions"][1] == 1380, f"Champions count mismatch: {seg_map['Champions']}"
    assert seg_map["At risk"][1] == 713, f"At risk count mismatch: {seg_map['At risk']}"

    print("\n=== Warehouse Reconciliation Summary ===")
    print(f"Sales lines: {db_sales_rows:,} | Revenue: {db_sales_rev:,.2f}")
    print(f"Buyers: {db_buyers:,} | Buyer orders: {db_orders:,}")
    print(
        f"Eligible 90d cohorts (2010-01 to 2011-08): {cohort_row[0]:,} buyers, "
        f"{cohort_row[1]:,} returned ({cohort_row[2]}%)"
    )
    print(
        f"Cancellations: {rev_row[0]:,} lines, value {rev_row[2]:,.2f} | "
        f"Same-day reversals: {rev_row[1]:,} lines, value {rev_row[3]:,.2f} ({rev_row[4]}%)"
    )
    print("\nRFM Segments:")
    for seg, buyers, b_share, rev, r_share in rfm_rows:
        print(f"  {seg:<18} {buyers:>5,} buyers ({b_share:>5.2f}%) | rev {rev:>11,.2f} ({r_share:>5.2f}%)")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Load retail star-schema warehouse.")
    parser.add_argument(
        "--backend",
        choices=["duckdb", "postgres", "both"],
        default="duckdb",
        help="Target warehouse backend.",
    )
    parser.add_argument(
        "--duckdb-path",
        type=Path,
        default=Path(os.getenv("DUCKDB_PATH", str(DEFAULT_DUCKDB))),
        help="Path to DuckDB database file.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run pandas vs. DuckDB reconciliation checks.",
    )
    args = parser.parse_args()

    if not CLEAN_PARQUET.exists():
        raise FileNotFoundError(
            f"Missing {CLEAN_PARQUET}. Run `python db/download_and_clean.py` first."
        )

    clean_df = pd.read_parquet(CLEAN_PARQUET)
    tables = build_star_schema(clean_df)

    if args.backend in ("duckdb", "both"):
        load_duckdb(tables, args.duckdb_path)
        if args.verify:
            verify_against_pandas(clean_df, args.duckdb_path)
    if args.backend in ("postgres", "both"):
        load_postgres(tables)


if __name__ == "__main__":
    main()
