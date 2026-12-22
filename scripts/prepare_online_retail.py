"""Build data/online_retail_orders.csv.gz from the raw Online Retail file.

Usage: python scripts/prepare_online_retail.py path/to/raw.csv   (or .xlsx)
Raw file: https://archive.ics.uci.edu/dataset/352/online+retail
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.retail import ORDERS_PATH, build_orders


def main(source: str) -> None:
    text = {"InvoiceNo": str, "StockCode": str}
    if source.endswith(".xlsx"):
        raw = pd.read_excel(source, dtype=text)
    else:
        raw = pd.read_csv(source, dtype=text)
        raw["InvoiceDate"] = pd.to_datetime(raw["InvoiceDate"], format="%m/%d/%Y %H:%M")
    orders = build_orders(raw)
    orders["customer_id"] = orders["customer_id"].astype(int)
    orders.to_csv(ORDERS_PATH, index=False, compression={"method": "gzip", "mtime": 0})
    print(f"{len(raw):,} raw lines -> {len(orders):,} invoices from {orders['customer_id'].nunique():,} customers")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
