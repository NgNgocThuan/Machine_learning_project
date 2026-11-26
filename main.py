# -*- coding: utf-8 -*-
"""
Pipeline Data Cleaning hợp nhất cho dự án UCI Online Retail.

Luồng xử lý (không double-count, giữ nguyên 5 module thành viên trong 02_cleaning/):
1. Đọc dữ liệu gốc 01_data/raw/Online Retail.xlsx và tạo RowID (dòng Excel gốc = index + 2).
2. Chạy logic nhận diện từ 5 module trên cùng DataFrame gốc:
   - TV5 (Thuận): Exact duplicate trên 8 cột gốc.
   - TV1 (Phúc): Missing CustomerID & phân loại R1..R6.
   - TV2 (Quân): Hóa đơn hủy (C, Quantity < 0) & điều chỉnh kho (non-C, Quantity < 0).
   - TV4 (Phong gầy): Phân loại StockCode sản phẩm thật (kể cả PADS, DCGS*) vs non-product.
   - TV3 (Phong béo): UnitPrice < 0, UnitPrice == 0, Quantity == 0, Extreme Quantity (log-IQR k=3),
                      TotalSpent, TotalSpent_capped (winsorize 99.9%) và cờ cảnh báo FLAG_*.
3. Gộp cờ và áp dụng bảng quy tắc ưu tiên thống nhất (mỗi RowID có đúng 1 FinalDecision & 1 FinalReason).
4. Xuất:
   - 04_processed/cleaned_transactions.csv
   - 04_processed/cleaning_before_after.csv
   - 04_processed/cleaning_removal_summary.csv
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT_DIR / "01_data" / "raw" / "Online Retail.xlsx"
DEFAULT_OUTDIR = ROOT_DIR / "04_processed"


def _load_module(name: str, rel_path: str):
    path = ROOT_DIR / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_cleaning_pipeline(
    input_path: Path = DEFAULT_INPUT,
    outdir: Path = DEFAULT_OUTDIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Load 5 member modules
    m1 = _load_module("m1_missing", "02_cleaning/01_phuc_missing_customers.py")
    m2 = _load_module("m2_cancel", "02_cleaning/02_quan_cancellation.py")
    m3 = _load_module("m3_pq", "02_cleaning/03_phong_beo_price_quantity.py")
    m4 = _load_module("m4_stock", "02_cleaning/04_phong_gay_special_stockcode.py")
    m5 = _load_module("m5_dup", "02_cleaning/05_thuan_duplicate_consistency.py")

    print(f"Đang đọc dữ liệu gốc: {input_path}")
    df_raw = pd.read_excel(input_path)
    df = df_raw.copy()
    df.insert(0, "RowID", df.index + 2)

    orig_cols = [
        "InvoiceNo", "StockCode", "Description", "Quantity",
        "InvoiceDate", "UnitPrice", "CustomerID", "Country",
    ]
    inv_str = df["InvoiceNo"].astype(str).str.strip().str.upper()

    # 1) TV5: Exact duplicate (trên 8 cột gốc, giữ dòng RowID nhỏ nhất làm đại diện)
    is_dup_extra = df.duplicated(subset=orig_cols, keep="first")

    # 2) TV1: Missing CustomerID
    is_missing_cust = df["CustomerID"].isna()
    _, unid_df, _ = m1.handle_missing_customers(df_raw)
    missing_reason = pd.Series("", index=df.index, dtype=object)
    missing_reason.loc[unid_df.index] = unid_df["missing_reason"]

    # 3) TV2: Cancellation vs Stock Adjustment
    is_cancel = inv_str.str.startswith("C", na=False) & (df["Quantity"] < 0)
    is_adj_invoice = inv_str.str.startswith("A", na=False)
    is_neg_non_c = (~inv_str.str.startswith("C", na=False)) & (df["Quantity"] < 0)

    # 4) TV4: Unified StockCode classification (keeps PADS & DCGS*)
    m4_df = m4.gan_nhom_ma(df_raw)
    is_product_code = m4_df["LaSanPham"].astype(bool)
    stock_group = m4_df["NhomMa"]

    # 5) TV3: Price / Quantity anomalies & warning flags
    q, p = df["Quantity"], df["UnitPrice"]
    is_neg_price = p < 0
    is_zero_price = p == 0
    is_zero_qty = q == 0

    # Ngưỡng Extreme Quantity tính trên tập bán sạch (Quantity > 0, UnitPrice > 0, sản phẩm thật, không phải C)
    clean_base = (q > 0) & (p > 0) & is_product_code & (~inv_str.str.startswith("C", na=False))
    qty_extreme_thr = m3.log_iqr_fence(q[clean_base], m3.IQR_K_EXTREME)
    qty_high_thr = m3.log_iqr_fence(q[clean_base], m3.IQR_K_HIGH)
    val_extreme_thr = m3.log_iqr_fence((q * p)[clean_base], m3.IQR_K_EXTREME)
    is_extreme_qty = q.abs() > qty_extreme_thr

    # Gán đúng 1 FinalReason theo thứ tự ưu tiên (không double-count)
    conditions = [
        is_dup_extra,
        is_missing_cust,
        is_adj_invoice,
        ~is_product_code,
        is_neg_price | is_zero_qty,
        is_neg_non_c,
        is_zero_price,
        is_extreme_qty,
        is_cancel,
    ]
    reasons = [
        "REMOVE_EXACT_DUPLICATE_EXTRA",
        "REMOVE_MISSING_CUSTOMER_ID",
        "REMOVE_ADJUSTMENT_INVOICE",
        "REMOVE_NON_PRODUCT_CODE",
        "REMOVE_INVALID_PRICE_OR_ZERO_QTY",
        "REMOVE_STOCK_ADJUSTMENT",
        "REMOVE_ZERO_PRICE",
        "REMOVE_EXTREME_QUANTITY",
        "KEEP_CANCEL_RETURN",
    ]
    df["FinalReason"] = np.select(conditions, reasons, default="KEEP_NORMAL_SALE")
    df["FinalDecision"] = np.where(df["FinalReason"].str.startswith("KEEP_"), "KEEP", "REMOVE")
    df["IsCancellation"] = is_cancel
    df["StockCodeGroup"] = stock_group.values
    df["MissingCustomerReason"] = missing_reason.values

    # Lọc dữ liệu sạch
    df_clean = df[df["FinalDecision"] == "KEEP"].copy()
    df_clean["CustomerID"] = df_clean["CustomerID"].astype("int64").astype(str)
    df_clean["InvoiceNo"] = df_clean["InvoiceNo"].astype(str).str.strip()
    df_clean["StockCode"] = df_clean["StockCode"].astype(str).str.strip()
    df_clean["Description"] = df_clean["Description"].astype(str).str.strip()

    # TotalSpent & TotalSpent_capped (winsorize trên giao dịch mua dương)
    df_clean["TotalSpent"] = (df_clean["Quantity"] * df_clean["UnitPrice"]).round(2)
    pos_spent = df_clean.loc[df_clean["TotalSpent"] > 0, "TotalSpent"]
    spent_cap = float(pos_spent.quantile(m3.WINSOR_Q))
    df_clean["TotalSpent_capped"] = df_clean["TotalSpent"].clip(upper=spent_cap)

    # Cờ cảnh báo cho tập sạch (chỉ đánh dấu, không loại)
    normal_mask = df_clean["FinalReason"] == "KEEP_NORMAL_SALE"
    grp = df_clean.loc[normal_mask].groupby("StockCode")["UnitPrice"]
    med_price = grp.transform("median")
    cnt_price = grp.transform("size")
    ratio = (df_clean.loc[normal_mask, "UnitPrice"] / med_price).where(cnt_price >= m3.MIN_ROWS_PER_STOCK)

    df_clean["FLAG_HIGH_QTY"] = False
    df_clean["FLAG_PRICE_SUSPECT"] = False
    df_clean["FLAG_HIGH_VALUE"] = df_clean["TotalSpent"].abs() > val_extreme_thr
    df_clean.loc[normal_mask, "FLAG_HIGH_QTY"] = df_clean.loc[normal_mask, "Quantity"] > qty_high_thr
    df_clean.loc[normal_mask, "FLAG_PRICE_SUSPECT"] = (
        (ratio > m3.PRICE_RATIO_HIGH) | (ratio < m3.PRICE_RATIO_LOW)
    ).fillna(False)

    # Sắp xếp cột gọn gàng
    out_cols = [
        "RowID", "InvoiceNo", "StockCode", "Description", "Quantity",
        "InvoiceDate", "UnitPrice", "CustomerID", "Country",
        "TotalSpent", "TotalSpent_capped", "IsCancellation",
        "StockCodeGroup", "FLAG_HIGH_QTY", "FLAG_PRICE_SUSPECT",
        "FLAG_HIGH_VALUE", "FinalReason",
    ]
    df_clean = df_clean[out_cols].reset_index(drop=True)

    # Báo cáo tổng hợp lý do (tổng = 541.909, không double-count)
    reason_counts = (
        df.groupby(["FinalDecision", "FinalReason"])
        .size()
        .rename("RowCount")
        .reset_index()
        .sort_values(["FinalDecision", "RowCount"], ascending=[True, False])
        .reset_index(drop=True)
    )
    reason_counts["Percentage_%"] = (reason_counts["RowCount"] / len(df) * 100).round(4)

    # Báo cáo Before / After
    raw_spent = (df_raw["Quantity"] * df_raw["UnitPrice"]).sum()
    clean_spent = df_clean["TotalSpent"].sum()
    before_after = pd.DataFrame([
        {"Metric": "Total Rows", "Before": len(df_raw), "After": len(df_clean)},
        {"Metric": "Exact Duplicate Extra Rows", "Before": int(is_dup_extra.sum()), "After": int(df_clean.duplicated(subset=orig_cols).sum())},
        {"Metric": "Missing CustomerID Rows", "Before": int(df_raw["CustomerID"].isna().sum()), "After": int(df_clean["CustomerID"].isna().sum())},
        {"Metric": "Unique Customers", "Before": int(df_raw["CustomerID"].nunique()), "After": int(df_clean["CustomerID"].nunique())},
        {"Metric": "Unique Invoices", "Before": int(df_raw["InvoiceNo"].astype(str).nunique()), "After": int(df_clean["InvoiceNo"].nunique())},
        {"Metric": "Unique StockCodes", "Before": int(df_raw["StockCode"].astype(str).nunique()), "After": int(df_clean["StockCode"].nunique())},
        {"Metric": "Cancellation Rows (C, Qty < 0)", "Before": int(is_cancel.sum()), "After": int(df_clean["IsCancellation"].sum())},
        {"Metric": "Total Net Revenue (TotalSpent)", "Before": round(float(raw_spent), 2), "After": round(float(clean_spent), 2)},
        {"Metric": "Quantity Min", "Before": float(df_raw["Quantity"].min()), "After": float(df_clean["Quantity"].min())},
        {"Metric": "Quantity Max", "Before": float(df_raw["Quantity"].max()), "After": float(df_clean["Quantity"].max())},
        {"Metric": "UnitPrice Min", "Before": float(df_raw["UnitPrice"].min()), "After": float(df_clean["UnitPrice"].min())},
        {"Metric": "UnitPrice Max", "Before": float(df_raw["UnitPrice"].max()), "After": float(df_clean["UnitPrice"].max())},
    ])

    # Xuất file
    clean_path = outdir / "cleaned_transactions.csv"
    ba_path = outdir / "cleaning_before_after.csv"
    sum_path = outdir / "cleaning_removal_summary.csv"

    df_clean.to_csv(clean_path, index=False, encoding="utf-8-sig")
    before_after.to_csv(ba_path, index=False, encoding="utf-8-sig")
    reason_counts.to_csv(sum_path, index=False, encoding="utf-8-sig")

    print(f"Đã xuất dữ liệu sạch: {clean_path} ({len(df_clean):,} dòng)")
    print("\n=== BẢNG BEFORE / AFTER ===")
    print(before_after.to_string(index=False))
    print("\n=== TỔNG HỢP LÝ DO (KHÔNG DOUBLE-COUNT) ===")
    print(reason_counts.to_string(index=False))

    return df_clean, before_after, reason_counts


def main():
    parser = argparse.ArgumentParser(description="Chạy pipeline làm sạch dữ liệu Online Retail.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Đường dẫn file Online Retail.xlsx")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR, help="Thư mục xuất kết quả")
    args = parser.parse_args()
    build_cleaning_pipeline(input_path=args.input, outdir=args.outdir)


if __name__ == "__main__":
    main()

