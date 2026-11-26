# -*- coding: utf-8 -*-
"""
Phase 3: Customer-level Aggregation & Feature Engineering (Zero Data Leakage).

Nguyên tắc chống Data Leakage:
- History Period   : 2010-12-01 -> 2011-09-30 23:59:59 (dùng để tính toàn bộ Features).
- Prediction Period: 2011-10-01 -> 2011-12-09 12:50:00 (CHỈ dùng để gán nhãn Return = 0/1).
- Tập khách hàng   : Các khách hàng có ít nhất 1 giao dịch mua hợp lệ trong History Period.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT_DIR / "04_processed" / "cleaned_transactions.csv"
DEFAULT_OUTDIR = ROOT_DIR / "05_feature_engineering"
DEFAULT_CUTOFF = "2011-09-30 23:59:59"


def build_customer_dataset(
    input_path: Path = DEFAULT_INPUT,
    outdir: Path = DEFAULT_OUTDIR,
    cutoff_str: str = DEFAULT_CUTOFF,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, parse_dates=["InvoiceDate"], dtype={"CustomerID": str, "InvoiceNo": str, "StockCode": str})
    cutoff = pd.Timestamp(cutoff_str)

    history_df = df[df["InvoiceDate"] <= cutoff].copy()
    future_df = df[df["InvoiceDate"] > cutoff].copy()

    # Chỉ giữ giao dịch mua hợp lệ để tính các chỉ số mua hàng
    hist_sales = history_df[~history_df["IsCancellation"]].copy()
    hist_cancels = history_df[history_df["IsCancellation"]].copy()
    fut_sales = future_df[~future_df["IsCancellation"]].copy()

    # Aggregate từ giao dịch mua hợp lệ trong History Period
    sales_agg = hist_sales.groupby("CustomerID").agg(
        FirstPurchaseDate=("InvoiceDate", "min"),
        LastPurchaseDate=("InvoiceDate", "max"),
        Frequency=("InvoiceNo", "nunique"),
        GrossMonetary=("TotalSpent", "sum"),
        Monetary_capped=("TotalSpent_capped", "sum"),
        TotalQuantity=("Quantity", "sum"),
        UniqueProducts=("StockCode", "nunique"),
        PrimaryCountry=("Country", lambda s: s.mode().iloc[0] if len(s) else "Unknown"),
    ).reset_index()

    # Doanh thu ròng (bao gồm cả đơn hủy trong History Period)
    net_agg = history_df.groupby("CustomerID").agg(
        Monetary=("TotalSpent", "sum"),
    ).reset_index()

    # Thống kê hủy đơn trong History Period
    cancel_agg = hist_cancels.groupby("CustomerID").agg(
        CancellationCount=("InvoiceNo", "nunique"),
        ReturnCount=("RowID", "size"),
    ).reset_index()

    # Gộp tất cả trên tập khách hàng đã từng mua trong History Period
    cust = sales_agg.merge(net_agg, on="CustomerID", how="left")
    cust = cust.merge(cancel_agg, on="CustomerID", how="left")
    cust["CancellationCount"] = cust["CancellationCount"].fillna(0).astype(int)
    cust["ReturnCount"] = cust["ReturnCount"].fillna(0).astype(int)

    # Feature dẫn xuất
    cust["Recency"] = (cutoff - cust["LastPurchaseDate"]).dt.total_seconds().div(86400.0).round(2)
    cust["CustomerTenureDays"] = (cust["LastPurchaseDate"] - cust["FirstPurchaseDate"]).dt.total_seconds().div(86400.0).round(2)
    cust["AverageOrderValue"] = (cust["GrossMonetary"] / cust["Frequency"]).round(2)
    cust["AverageQuantityPerInvoice"] = (cust["TotalQuantity"] / cust["Frequency"]).round(2)
    cust["Monetary"] = cust["Monetary"].round(2)
    cust["GrossMonetary"] = cust["GrossMonetary"].round(2)
    cust["Monetary_capped"] = cust["Monetary_capped"].round(2)
    cust["IsUK"] = (cust["PrimaryCountry"] == "United Kingdom").astype(int)

    # Gán nhãn Return từ Prediction Period (CHỈ tính khách có mua hàng hợp lệ trong tương lai)
    returned_customers = set(fut_sales["CustomerID"].unique())
    cust["Return"] = cust["CustomerID"].isin(returned_customers).astype(int)

    # Chọn cột xuất cuối cùng
    feature_cols = [
        "CustomerID",
        "Recency",
        "Frequency",
        "Monetary",
        "GrossMonetary",
        "Monetary_capped",
        "TotalQuantity",
        "UniqueProducts",
        "AverageOrderValue",
        "AverageQuantityPerInvoice",
        "CustomerTenureDays",
        "CancellationCount",
        "ReturnCount",
        "IsUK",
        "PrimaryCountry",
        "Return",
    ]
    cust = cust[feature_cols].sort_values("CustomerID").reset_index(drop=True)

    # Thống kê mô tả các feature số
    num_cols = [
        "Recency", "Frequency", "Monetary", "GrossMonetary", "Monetary_capped",
        "TotalQuantity", "UniqueProducts", "AverageOrderValue",
        "AverageQuantityPerInvoice", "CustomerTenureDays",
        "CancellationCount", "ReturnCount", "IsUK", "Return",
    ]
    summary = cust[num_cols].describe().T.reset_index().rename(columns={"index": "Feature"})

    dataset_path = outdir / "customer_dataset.csv"
    summary_path = outdir / "feature_summary.csv"
    cust.to_csv(dataset_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    n_ret1 = int((cust["Return"] == 1).sum())
    n_ret0 = int((cust["Return"] == 0).sum())
    print(f"History Period   : <= {cutoff}")
    print(f"Prediction Period: >  {cutoff}")
    print(f"Customer dataset : {dataset_path} ({len(cust):,} khách hàng)")
    print(f"Class balance    : Return=1: {n_ret1:,} ({n_ret1/len(cust)*100:.2f}%) | Return=0: {n_ret0:,} ({n_ret0/len(cust)*100:.2f}%)")
    return cust, summary


def main():
    parser = argparse.ArgumentParser(description="Tạo customer-level dataset cho dự đoán Return.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--cutoff", default=DEFAULT_CUTOFF)
    args = parser.parse_args()
    build_customer_dataset(input_path=args.input, outdir=args.outdir, cutoff_str=args.cutoff)


if __name__ == "__main__":
    main()

