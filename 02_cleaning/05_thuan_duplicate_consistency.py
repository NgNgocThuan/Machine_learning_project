# -*- coding: utf-8 -*-
"""
Thuận - Duplicate + Consistency analysis cho UCI Online Retail.

Mục tiêu:
1. Phát hiện exact duplicate dựa trên toàn bộ 8 cột gốc.
2. Tạo RowID để truy vết về file Excel gốc.
3. Đối chiếu duplicate với các quy tắc:
   - Missing CustomerID
   - Hóa đơn hủy/hoàn trả
   - Quantity âm nhưng không phải hóa đơn C
   - UnitPrice <= 0
   - StockCode đặc biệt
   - Quantity cực đoan
4. Tạo báo cáo ở 2 mức:
   - Theo từng dòng duplicate
   - Theo từng nhóm duplicate
5. Không tự kết luận duplicate là "sai nghiệp vụ".
   Exact duplicate chỉ được xem là bản ghi trùng về mặt dữ liệu.
   Quyết định cuối của pipeline chung vẫn có thể áp dụng thêm rule nghiệp vụ khác.

Cách dùng:
    python analyze_duplicate_consistency.py
    python analyze_duplicate_consistency.py --input "Online Retail.xlsx" --outdir output
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. DANH SÁCH STOCKCODE THEO QUY TẮC ĐÃ THỐNG NHẤT
# ============================================================

# Không phải sản phẩm -> loại khỏi tập sản phẩm.
SPECIAL_CODES_REMOVE = {
    "POST",
    "DOT",
    "M",
    "C2",
    "D",
    "S",
    "BANK CHARGES",
    "AMAZONFEE",
    "CRUK",
    "B",
    "GIFT_0001_10",
    "GIFT_0001_20",
    "GIFT_0001_30",
    "GIFT_0001_40",
    "GIFT_0001_50",
}

# Sản phẩm thật dù mã không theo mẫu thông thường.
SPECIAL_CODES_KEEP = {
    "PADS",
}

SPECIAL_PREFIXES_KEEP = ("DCGS",)


# ============================================================
# 2. ĐỌC DỮ LIỆU
# ============================================================

def load_data(input_path: str | Path) -> pd.DataFrame:
    """Đọc dữ liệu gốc và thêm RowID để truy vết."""
    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {input_path}")

    if input_path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(input_path)
    elif input_path.suffix.lower() == ".csv":
        df = pd.read_csv(input_path, encoding="utf-8-sig")
    else:
        raise ValueError("Chỉ hỗ trợ .xlsx, .xls hoặc .csv")

    required = {
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "UnitPrice",
        "CustomerID",
        "Country",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc: {sorted(missing)}")

    # RowID = dòng Excel thực tế nếu file có header ở dòng 1.
    df.insert(0, "RowID", df.index + 2)

    # Cột chuẩn hóa nội bộ, không xuất ra báo cáo cuối.
    df["_InvoiceNo_str"] = df["InvoiceNo"].astype(str).str.strip().str.upper()
    df["_StockCode_str"] = df["StockCode"].astype(str).str.strip().str.upper()

    return df


# ============================================================
# 3. HÀM NHẬN DIỆN CÁC VẤN ĐỀ
# ============================================================

def is_cancellation(df: pd.DataFrame) -> pd.Series:
    """Hóa đơn C + Quantity âm."""
    return (
        df["_InvoiceNo_str"].str.startswith("C", na=False)
        & df["Quantity"].lt(0)
    )


def is_negative_qty_non_cancellation(df: pd.DataFrame) -> pd.Series:
    """Quantity âm nhưng không phải hóa đơn C."""
    return (
        df["Quantity"].lt(0)
        & ~df["_InvoiceNo_str"].str.startswith("C", na=False)
    )


def is_special_code_remove(df: pd.DataFrame) -> pd.Series:
    """StockCode thuộc danh sách mã không phải sản phẩm."""
    return df["_StockCode_str"].isin(SPECIAL_CODES_REMOVE)


def is_special_code_keep(df: pd.DataFrame) -> pd.Series:
    """StockCode là sản phẩm ngoài mẫu nhưng vẫn được giữ."""
    code = df["_StockCode_str"]

    return (
        code.isin(SPECIAL_CODES_KEEP)
        | code.str.startswith(SPECIAL_PREFIXES_KEEP, na=False)
    )


def is_special_code(df: pd.DataFrame) -> pd.Series:
    """
    Chỉ đánh dấu mã đặc biệt cần loại.
    Các mã PADS/DCGS... được giữ theo báo cáo nhóm.
    """
    return is_special_code_remove(df) & ~is_special_code_keep(df)


def calculate_extreme_quantity_mask(
    df: pd.DataFrame,
    k: float = 3.0,
) -> tuple[pd.Series, float]:
    """
    Tính ngưỡng Quantity cực đoan theo log-IQR:
        fence = 10 ** (Q3 + k * IQR)

    Chỉ tính ngưỡng từ các dòng bán tương đối sạch:
    Quantity > 0, UnitPrice > 0, là sản phẩm, không phải hóa đơn C.
    """
    normal_base = (
        df["Quantity"].gt(0)
        & df["UnitPrice"].gt(0)
        & ~is_special_code(df)
        & ~df["_InvoiceNo_str"].str.startswith("C", na=False)
    )

    values = df.loc[normal_base, "Quantity"]
    values = values[values > 0]

    if values.empty:
        return pd.Series(False, index=df.index), np.nan

    log_values = np.log10(values.astype(float))
    q1, q3 = np.percentile(log_values, [25, 75])
    fence = float(10 ** (q3 + k * (q3 - q1)))

    return df["Quantity"].abs().gt(fence), fence


# ============================================================
# 4. PHÁT HIỆN EXACT DUPLICATE
# ============================================================

def detect_exact_duplicates(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Exact duplicate = toàn bộ 8 thuộc tính gốc giống nhau.
    RowID không được đưa vào khóa duplicate.
    """
    original_columns = [
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "UnitPrice",
        "CustomerID",
        "Country",
    ]

    duplicate_group_mask = df.duplicated(
        subset=original_columns,
        keep=False,
    )

    dup = df.loc[duplicate_group_mask].copy()

    if dup.empty:
        return dup, original_columns

    # Tạo khóa nhóm ổn định từ 8 cột gốc.
    key = (
        dup[original_columns]
        .astype(object)
        .fillna("<NA>")
        .astype(str)
        .agg("||".join, axis=1)
    )

    dup["DuplicateGroupID"] = key.factorize(sort=True)[0] + 1
    dup["RepeatCount"] = dup.groupby("DuplicateGroupID")["RowID"].transform("size")

    # Dòng có RowID nhỏ nhất là đại diện.
    representatives = dup.groupby("DuplicateGroupID")["RowID"].transform("min")
    dup["IsRepresentative"] = dup["RowID"].eq(representatives)

    return dup, original_columns


# ============================================================
# 5. GẮN CÁC CỜ CONSISTENCY
# ============================================================

def add_consistency_flags(
    dup: pd.DataFrame,
    full_df: pd.DataFrame,
) -> tuple[pd.DataFrame, float]:
    """Gắn các cờ consistency vào từng dòng duplicate."""
    result = dup.copy()

    # Các cờ trực tiếp.
    result["MissingCustomer"] = result["CustomerID"].isna()
    result["Cancellation"] = is_cancellation(result)
    result["NegativeQtyNonCancellation"] = is_negative_qty_non_cancellation(result)
    result["InvalidPrice"] = result["UnitPrice"].le(0)
    result["SpecialCode"] = is_special_code(result)
    result["SpecialCodeKept"] = is_special_code_keep(result)
    result["SpecialCodeRemoved"] = is_special_code_remove(result)

    # Quantity cực đoan.
    extreme_mask, threshold = calculate_extreme_quantity_mask(full_df)
    rowid_to_extreme = pd.Series(
        extreme_mask.to_numpy(),
        index=full_df["RowID"].to_numpy(),
    )

    result["ExtremeQuantity"] = (
        result["RowID"]
        .map(rowid_to_extreme)
        .fillna(False)
        .astype(bool)
    )

    return result, threshold


# ============================================================
# 6. TỔNG HỢP THEO NHÓM DUPLICATE
# ============================================================

def build_group_summary(
    dup: pd.DataFrame,
) -> pd.DataFrame:
    """Tạo một dòng cho mỗi nhóm exact duplicate."""

    grouped = (
        dup.groupby("DuplicateGroupID")
        .agg(
            RepeatCount=("RepeatCount", "first"),
            AnyMissingCustomer=("MissingCustomer", "any"),
            AnyCancellation=("Cancellation", "any"),
            AnyNegativeQtyNonCancellation=("NegativeQtyNonCancellation", "any"),
            AnyInvalidPrice=("InvalidPrice", "any"),
            AnySpecialCode=("SpecialCode", "any"),
            AnySpecialCodeKept=("SpecialCodeKept", "any"),
            AnyExtremeQuantity=("ExtremeQuantity", "any"),
            RepresentativeRowID=("RowID", "min"),
            InvoiceNo=("InvoiceNo", "first"),
            StockCode=("StockCode", "first"),
            Description=("Description", "first"),
            Quantity=("Quantity", "first"),
            InvoiceDate=("InvoiceDate", "first"),
            UnitPrice=("UnitPrice", "first"),
            CustomerID=("CustomerID", "first"),
            Country=("Country", "first"),
        )
        .reset_index()
    )

    def make_reason(row: pd.Series) -> str:
        reasons = []

        if row["AnyMissingCustomer"]:
            reasons.append("MISSING_CUSTOMER")
        if row["AnyCancellation"]:
            reasons.append("CANCELLATION")
        if row["AnyNegativeQtyNonCancellation"]:
            reasons.append("NEGATIVE_QTY_NON_CANCELLATION")
        if row["AnyInvalidPrice"]:
            reasons.append("INVALID_PRICE")
        if row["AnySpecialCode"]:
            reasons.append("SPECIAL_CODE")
        if row["AnySpecialCodeKept"]:
            reasons.append("SPECIAL_CODE_KEPT_PRODUCT")
        if row["AnyExtremeQuantity"]:
            reasons.append("EXTREME_QUANTITY")

        return (
            "PURE_EXACT_DUPLICATE"
            if not reasons
            else ";".join(reasons)
        )

    grouped["ConsistencyReason"] = grouped.apply(make_reason, axis=1)
    grouped["DuplicateCountToRemove"] = grouped["RepeatCount"] - 1

    # Chỉ mô tả quyết định duplicate, không thay thế các rule nghiệp vụ khác.
    grouped["FinalDecision"] = np.where(
        grouped["RepeatCount"] > 1,
        "KEEP_ONE_REMOVE_EXACT_DUPLICATE_EXTRAS",
        "NO_ACTION",
    )

    grouped["OtherRuleRequired"] = np.where(
        grouped["ConsistencyReason"].eq("PURE_EXACT_DUPLICATE"),
        "NO",
        "YES",
    )

    return grouped


# ============================================================
# 7. TẠO BÁO CÁO TỪNG DÒNG
# ============================================================

def build_row_report(
    dup: pd.DataFrame,
    group_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Gắn quyết định và diễn giải xuống từng dòng duplicate."""

    result = dup.merge(
        group_summary[
            [
                "DuplicateGroupID",
                "ConsistencyReason",
                "FinalDecision",
                "OtherRuleRequired",
            ]
        ],
        on="DuplicateGroupID",
        how="left",
    )

    result["RowDecision"] = np.where(
        result["IsRepresentative"],
        "KEEP_AS_DUPLICATE_REPRESENTATIVE",
        "REMOVE_AS_EXACT_DUPLICATE_EXTRA",
    )

    result["Interpretation"] = (
        "Exact duplicate về mặt dữ liệu; giữ 1 dòng đại diện và loại "
        "các bản sao dư. Nếu có cờ consistency khác thì tiếp tục áp dụng "
        "quy tắc nghiệp vụ tương ứng."
    )

    columns = [
        "DuplicateGroupID",
        "RowID",
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "UnitPrice",
        "CustomerID",
        "Country",
        "RepeatCount",
        "IsRepresentative",
        "MissingCustomer",
        "Cancellation",
        "NegativeQtyNonCancellation",
        "InvalidPrice",
        "SpecialCode",
        "SpecialCodeKept",
        "SpecialCodeRemoved",
        "ExtremeQuantity",
        "ConsistencyReason",
        "OtherRuleRequired",
        "FinalDecision",
        "RowDecision",
        "Interpretation",
    ]

    return result[columns].sort_values(
        by=["InvoiceNo", "StockCode", "RowID"]
    ).reset_index(drop=True)


# ============================================================
# 8. CHẠY PHÂN TÍCH + XUẤT FILE
# ============================================================

def analyze_duplicate_consistency(
    input_path: str | Path = "Online Retail.xlsx",
    outdir: str | Path = "output",
) -> dict:
    """Chạy toàn bộ phân tích và trả về thống kê."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = load_data(input_path)

    dup, original_columns = detect_exact_duplicates(df)
    duplicate_extra_mask = df.duplicated(
        subset=original_columns,
        keep="first",
    )

    # Không có duplicate.
    if dup.empty:
        empty_row_report = pd.DataFrame()
        empty_group_report = pd.DataFrame()

        row_path = outdir / "duplicate_consistency_report_enhanced.csv"
        group_path = outdir / "duplicate_group_summary.csv"

        empty_row_report.to_csv(row_path, index=False, encoding="utf-8-sig")
        empty_group_report.to_csv(group_path, index=False, encoding="utf-8-sig")

        return {
            "total_rows": len(df),
            "duplicate_groups": 0,
            "rows_in_duplicate_groups": 0,
            "duplicate_extra_rows": int(duplicate_extra_mask.sum()),
            "row_report": str(row_path),
            "group_report": str(group_path),
        }

    dup, extreme_threshold = add_consistency_flags(dup, df)
    group_summary = build_group_summary(dup)
    row_report = build_row_report(dup, group_summary)

    row_path = outdir / "duplicate_consistency_report_enhanced.csv"
    group_path = outdir / "duplicate_group_summary.csv"

    row_report.to_csv(
        row_path,
        index=False,
        encoding="utf-8-sig",
    )
    group_summary.to_csv(
        group_path,
        index=False,
        encoding="utf-8-sig",
    )

    pure_groups = int(
        group_summary["ConsistencyReason"]
        .eq("PURE_EXACT_DUPLICATE")
        .sum()
    )

    groups_with_other_issues = int(
        group_summary["OtherRuleRequired"]
        .eq("YES")
        .sum()
    )

    summary = {
        "total_rows": len(df),
        "duplicate_groups": int(group_summary["DuplicateGroupID"].nunique()),
        "rows_in_duplicate_groups": len(dup),
        "duplicate_extra_rows": int(duplicate_extra_mask.sum()),
        "pure_duplicate_groups": pure_groups,
        "groups_with_other_issues": groups_with_other_issues,
        "duplicate_rows_missing_customer": int(dup["MissingCustomer"].sum()),
        "duplicate_rows_cancellation": int(dup["Cancellation"].sum()),
        "duplicate_rows_negative_qty_non_cancellation": int(
            dup["NegativeQtyNonCancellation"].sum()
        ),
        "duplicate_rows_invalid_price": int(dup["InvalidPrice"].sum()),
        "duplicate_rows_special_code": int(dup["SpecialCode"].sum()),
        "duplicate_rows_special_code_kept": int(
            dup["SpecialCodeKept"].sum()
        ),
        "duplicate_rows_extreme_quantity": int(
            dup["ExtremeQuantity"].sum()
        ),
        "extreme_quantity_threshold": extreme_threshold,
        "row_report": str(row_path),
        "group_report": str(group_path),
    }

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phân tích Duplicate + Consistency cho Online Retail."
    )
    parser.add_argument(
        "--input",
        default="Online Retail.xlsx",
        help="Đường dẫn file Online Retail (.xlsx/.csv).",
    )
    parser.add_argument(
        "--outdir",
        default="output",
        help="Thư mục xuất báo cáo.",
    )
    args = parser.parse_args()

    summary = analyze_duplicate_consistency(
        input_path=args.input,
        outdir=args.outdir,
    )

    print("=== DUPLICATE + CONSISTENCY ===")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
