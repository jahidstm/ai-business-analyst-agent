"""Download and clean UCI Online Retail II into data/processed/clean_lines.parquet.

Usage:
    python db/download_and_clean.py
    python db/download_and_clean.py --source-path path/to/online_retail_II.xlsx
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_XLSX = ROOT / "data" / "raw" / "online_retail_II.xlsx"
CLEAN_PARQUET = ROOT / "data" / "processed" / "clean_lines.parquet"

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
UCI_XLSX_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00502/online_retail_II.xlsx"
)

# Non-merchandise lines: postage, fees, adjustments, samples, vouchers, and test codes.
SERVICE_CODES = {
    "POST",
    "DOT",
    "M",
    "C2",
    "C3",
    "D",
    "S",
    "B",
    "BANK CHARGES",
    "ADJUST",
    "ADJUST2",
    "AMAZONFEE",
    "CRUK",
    "GIFT",
    "TEST001",
    "TEST002",
}

EXPECTED_RAW_ROWS = 1_067_371
EXPECTED_OVERLAP_ROWS = 22_523


def _download_bytes(url: str, timeout: float = 180.0) -> bytes:
    """Download a file into memory with redirects enabled."""
    with (
        httpx.Client(follow_redirects=True, timeout=timeout) as client,
        client.stream("GET", url) as resp,
    ):
        resp.raise_for_status()
        chunks = [chunk for chunk in resp.iter_bytes(chunk_size=1024 * 256)]
    return b"".join(chunks)


def ensure_raw_excel(target_path: Path) -> Path:
    """Download Online Retail II if not already present locally."""
    if target_path.exists() and target_path.stat().st_size > 0:
        print(f"Using existing raw file: {target_path} ({target_path.stat().st_size / 1e6:.1f} MB)")
        return target_path

    target_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading UCI Online Retail II zip from {UCI_ZIP_URL} ...")
    try:
        zip_bytes = _download_bytes(UCI_ZIP_URL)
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            xlsx_members = [m for m in zf.namelist() if m.lower().endswith(".xlsx")]
            if not xlsx_members:
                raise FileNotFoundError("No .xlsx file found inside downloaded zip archive.")
            with zf.open(xlsx_members[0]) as src, target_path.open("wb") as dst:
                dst.write(src.read())
        print(f"Extracted {xlsx_members[0]} -> {target_path}")
        return target_path
    except (httpx.HTTPError, zipfile.BadZipFile, FileNotFoundError, OSError) as exc:
        print(f"Zip download failed ({exc}); falling back to direct .xlsx URL ...")

    xlsx_bytes = _download_bytes(UCI_XLSX_URL, timeout=600.0)
    target_path.write_bytes(xlsx_bytes)
    print(f"Downloaded {target_path} ({len(xlsx_bytes) / 1e6:.1f} MB)")
    return target_path


def load_raw_sheets(xlsx_path: Path) -> pd.DataFrame:
    """Load both workbook sheets and append a sheet identifier column."""
    sheets = pd.read_excel(
        xlsx_path,
        sheet_name=["Year 2009-2010", "Year 2010-2011"],
        engine="openpyxl",
        dtype={"Invoice": str, "StockCode": str},
    )
    frames = []
    for sheet_name, frame in sheets.items():
        frame = frame.copy()
        frame["sheet"] = sheet_name
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def clean_retail_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Apply deterministic cleaning rules and return (clean_df, summary_stats)."""
    n_raw = len(df)
    assert n_raw == EXPECTED_RAW_ROWS, f"Expected {EXPECTED_RAW_ROWS} raw rows, got {n_raw}"

    df = df.copy()
    df["revenue"] = df["Quantity"] * df["Price"]
    raw_revenue = float(df["revenue"].sum())

    # The two sheets share Dec 1-9, 2010; verify exact equality and drop the first sheet's copy.
    first_sheet, second_sheet = sorted(df["sheet"].unique())
    overlap_start = df.loc[df["sheet"] == second_sheet, "InvoiceDate"].min()
    overlap_end = df.loc[df["sheet"] == first_sheet, "InvoiceDate"].max()
    in_overlap = (df["sheet"] == first_sheet) & (df["InvoiceDate"] >= overlap_start)

    dedup_cols = [
        "Invoice",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "Price",
        "Customer ID",
        "Country",
    ]
    left_overlap = df.loc[in_overlap, dedup_cols].sort_values(dedup_cols).reset_index(drop=True)
    right_overlap = (
        df.loc[(df["sheet"] == second_sheet) & (df["InvoiceDate"] <= overlap_end), dedup_cols]
        .sort_values(dedup_cols)
        .reset_index(drop=True)
    )
    assert left_overlap.equals(right_overlap), "Overlap rows differ between the two sheets."

    n_overlap = int(in_overlap.sum())
    assert n_overlap == EXPECTED_OVERLAP_ROWS, (
        f"Expected {EXPECTED_OVERLAP_ROWS} overlap rows, got {n_overlap}"
    )
    overlap_revenue = float(df.loc[in_overlap, "revenue"].sum())
    df = df.loc[~in_overlap].reset_index(drop=True)

    # Assign one mutually exclusive line_type in strict priority order:
    # service > zero price > cancel > sale.
    code_upper = df["StockCode"].str.upper()
    df["line_type"] = "sale"
    df.loc[df["Invoice"].str.startswith("C"), "line_type"] = "cancel"
    df.loc[df["Price"] <= 0, "line_type"] = "zero price"
    df.loc[code_upper.isin(SERVICE_CODES) | code_upper.str.startswith("GIFT_"), "line_type"] = (
        "service"
    )

    df["no_buyer"] = df["Customer ID"].isna()
    df["repeat_line"] = df.duplicated(subset=dedup_cols, keep="first")

    out = pd.DataFrame(
        {
            "invoice": df["Invoice"],
            "line_time": df["InvoiceDate"],
            "order_month": df["InvoiceDate"].dt.strftime("%Y-%m"),
            "stock_code": df["StockCode"],
            "description": df["Description"].map(lambda x: None if pd.isna(x) else str(x)).astype("string"),
            "quantity": df["Quantity"].astype("int64"),
            "price": df["Price"].astype("float64"),
            "revenue": df["revenue"].astype("float64"),
            "buyer_id": df["Customer ID"].astype("Int64"),
            "country": df["Country"].astype(str),
            "sheet": df["sheet"].astype(str),
            "line_type": df["line_type"].astype(str),
            "no_buyer": df["no_buyer"].astype(bool),
            "repeat_line": df["repeat_line"].astype(bool),
        }
    )

    # Post-cleaning invariants
    assert len(out) == n_raw - n_overlap
    assert abs(float(out["revenue"].sum()) - (raw_revenue - overlap_revenue)) < 0.01

    sales = out[out["line_type"] == "sale"]
    cancels = out[out["line_type"] == "cancel"]
    zero_price = out[out["line_type"] == "zero price"]

    assert (sales["quantity"] > 0).all() and (sales["price"] > 0).all()
    assert (cancels["quantity"] < 0).all() and (cancels["price"] > 0).all()
    assert (zero_price["price"] == 0).all()
    assert out["line_type"].isin(["sale", "cancel", "zero price", "service"]).all()
    assert out["buyer_id"].dropna().between(10_000, 99_999).all()

    summary = {
        "raw_rows": n_raw,
        "overlap_rows": n_overlap,
        "overlap_revenue": overlap_revenue,
        "clean_rows": len(out),
        "raw_revenue": raw_revenue,
        "clean_net_revenue": float(out["revenue"].sum()),
    }
    return out, summary


def print_reconciliation(out: pd.DataFrame, summary: dict[str, object]) -> None:
    """Print reconciliation counts and revenues for verification."""
    print(
        f"raw rows {summary['raw_rows']:,} -> overlap removed {summary['overlap_rows']:,} "
        f"(revenue {summary['overlap_revenue']:,.2f}) -> clean rows {summary['clean_rows']:,}"
    )
    print(
        f"net revenue: raw {summary['raw_revenue']:,.2f} -> clean {summary['clean_net_revenue']:,.2f}"
    )

    by_type = out.groupby("line_type").agg(
        rows=("invoice", "size"),
        revenue=("revenue", "sum"),
        invoices=("invoice", "nunique"),
        no_buyer=("no_buyer", "sum"),
    )
    by_type["share_of_net_revenue_%"] = 100.0 * by_type["revenue"] / out["revenue"].sum()
    print("\nLine type breakdown:")
    print(by_type.round(2).to_string())

    sales = out[out["line_type"] == "sale"]
    cancels = out[out["line_type"] == "cancel"]
    anon_sales_rev = float(sales.loc[sales["no_buyer"], "revenue"].sum())
    total_sales_rev = float(sales["revenue"].sum())
    print(
        f"\nsales: {len(sales):,} lines, revenue {total_sales_rev:,.2f}, "
        f"without buyer {anon_sales_rev:,.2f} ({100.0 * anon_sales_rev / total_sales_rev:.1f}%)"
    )
    print(
        f"buyers with >=1 sale: {sales['buyer_id'].nunique():,} | "
        f"sale invoices with buyer: {sales.loc[~sales['no_buyer'], 'invoice'].nunique():,}"
    )
    print(
        f"cancellations: {len(cancels):,} lines, value {-cancels['revenue'].sum():,.2f} "
        f"({100.0 * -cancels['revenue'].sum() / total_sales_rev:.1f}% of sale revenue)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and clean UCI Online Retail II.")
    parser.add_argument(
        "--source-path",
        type=Path,
        default=RAW_XLSX,
        help="Path to raw online_retail_II.xlsx (downloads if missing).",
    )
    args = parser.parse_args()

    xlsx_path = ensure_raw_excel(args.source_path)
    raw_df = load_raw_sheets(xlsx_path)
    clean_df, summary = clean_retail_data(raw_df)
    print_reconciliation(clean_df, summary)

    CLEAN_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(CLEAN_PARQUET, index=False)
    print(f"\nSaved {CLEAN_PARQUET} ({CLEAN_PARQUET.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
