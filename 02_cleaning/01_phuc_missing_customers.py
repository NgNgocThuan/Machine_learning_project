"""
NV1 - Xử lý khách hàng thiếu mã định danh (CustomerID) - Online Retail.

Nguyên tắc:
  * KHÔNG đọc-ghi đè file gốc; mọi hàm làm việc trên bản copy.
  * KHÔNG tự bịa CustomerID. Thiếu CustomerID là thiếu theo CẢ HÓA ĐƠN
    (3.710 hóa đơn thiếu toàn bộ dòng, không có hóa đơn nào thiếu một phần),
    nên không thể suy ra từ các dòng cùng InvoiceNo. Suy theo (thời điểm + quốc gia)
    chỉ đúng ~11,6% -> không đủ tin cậy (xem phần '6. Kiểm tra xác định khách' trong báo cáo).

Cách dùng (dòng lệnh):
    python handle_missing_customers.py Online_Retail.xlsx --report missing_customers_report.csv
    python handle_missing_customers.py Online_Retail.xlsx --save-clean clean.csv --save-unidentified unid.csv

Cách dùng (import):
    from handle_missing_customers import handle_missing_customers
    known, unidentified, report = handle_missing_customers(df)
"""
from __future__ import annotations

import argparse

import pandas as pd

# Mã đặc biệt không phải sản phẩm (phí, bưu phí, thủ công, chiết khấu...)
NON_PRODUCT_CODES = {
    "POST", "DOT", "M", "S", "D", "C2", "B", "PADS",
    "BANK CHARGES", "AMAZONFEE", "CRUK",
}

# Thứ tự quy tắc: dòng khớp quy tắc đầu tiên sẽ được gán lý do đó.
RULE_DESCRIPTIONS = {
    "R1_ADJUSTMENT_INVOICE": "Hóa đơn điều chỉnh nợ xấu (InvoiceNo bắt đầu bằng 'A') -> loại",
    "R2_MISSING_DESCRIPTION": "Thiếu Description (toàn bộ UnitPrice = 0, là điều chỉnh kho) -> loại",
    "R3_CANCELLED": "Hóa đơn hủy (InvoiceNo bắt đầu bằng 'C') không rõ khách -> loại",
    "R4_NON_PRODUCT_CODE": "StockCode dịch vụ/phí (POST, DOT, M, ...) -> loại",
    "R5_INVALID_VALUE": "UnitPrice <= 0 hoặc Quantity <= 0 -> loại",
    "R6_ANONYMOUS_SALE": "Bán hàng hợp lệ nhưng không rõ khách -> giữ riêng (khách vãng lai), "
                         "KHÔNG đưa vào mô hình mức khách hàng",
}


def classify_missing_rows(df: pd.DataFrame) -> pd.Series:
    """Trả về Series lý do xử lý cho mỗi dòng thiếu CustomerID (index khớp df)."""
    inv = df["InvoiceNo"].astype(str)
    reason = pd.Series("R6_ANONYMOUS_SALE", index=df.index)
    # Gán từ ưu tiên thấp -> cao để quy tắc đứng trước ghi đè cuối cùng.
    reason[(df["UnitPrice"] <= 0) | (df["Quantity"] <= 0)] = "R5_INVALID_VALUE"
    reason[df["StockCode"].astype(str).str.upper().isin(NON_PRODUCT_CODES)] = "R4_NON_PRODUCT_CODE"
    reason[inv.str.startswith("C")] = "R3_CANCELLED"
    reason[df["Description"].isna()] = "R2_MISSING_DESCRIPTION"
    reason[inv.str.startswith("A")] = "R1_ADJUSTMENT_INVOICE"
    return reason


def handle_missing_customers(df: pd.DataFrame):
    """
    Xử lý dòng thiếu CustomerID.

    Trả về (known, unidentified, report):
      known        : các dòng có CustomerID (CustomerID ép về chuỗi số nguyên) -> dùng cho mô hình.
      unidentified : các dòng thiếu CustomerID, thêm cột `missing_reason` (R1..R6).
      report       : DataFrame báo cáo, cột tiếng Việt (xuất ra missing_customers_report.csv).
    df gốc không bị thay đổi.
    """
    df = df.copy()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    miss = df["CustomerID"].isna()

    known = df[~miss].copy()
    known["CustomerID"] = known["CustomerID"].astype("int64").astype(str)

    unidentified = df[miss].copy()
    unidentified["missing_reason"] = classify_missing_rows(unidentified)

    report = build_report(df, unidentified)
    return known, unidentified, report


# ----------------------------------------------------------------------------
# Báo cáo
# ----------------------------------------------------------------------------
COLS = ["Phần", "Hạng mục", "Chỉ tiêu", "Số lượng", "Cơ sở (mẫu số)", "Tỷ lệ (%)", "Ghi chú"]


def _row(section, item, metric, count, base=None, note=""):
    pct = round(count / base * 100, 2) if base else None
    return [section, item, metric, count, base, pct, note]


def _inference_test(df: pd.DataFrame):
    """Đo độ tin cậy của việc suy CustomerID theo (InvoiceDate + Country) trên dữ liệu ĐÃ biết."""
    inv = df.groupby("InvoiceNo").agg(cid=("CustomerID", "first"),
                                      t=("InvoiceDate", "first"),
                                      c=("Country", "first"))
    kn = inv[inv["cid"].notna()]
    g = kn.groupby(["t", "c"])["cid"].agg(["size", "nunique"])
    g = g[g["size"] > 1]
    same = int((g["nunique"] == 1).sum())

    mi = inv[inv["cid"].isna()]
    keys = set(zip(kn["t"], kn["c"]))
    covered = sum((t, c) in keys for t, c in zip(mi["t"], mi["c"]))
    return len(g), same, covered, len(mi)


def _adjacent_same_customer(df: pd.DataFrame):
    """Trong các hóa đơn bán (số) đã biết khách, sắp theo số hóa đơn: bao nhiêu cặp liền kề cùng 1 khách."""
    inv = df[df["CustomerID"].notna()].groupby("InvoiceNo")["CustomerID"].first().reset_index()
    inv = inv[inv["InvoiceNo"].str.fullmatch(r"\d+")]
    inv["n"] = inv["InvoiceNo"].astype(int)
    c = inv.sort_values("n")["CustomerID"].to_numpy()
    return int((c[1:] == c[:-1]).sum()), len(c) - 1


def build_report(df: pd.DataFrame, unidentified: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    miss = df["CustomerID"].isna()
    n_miss = int(miss.sum())
    n_desc = int(df["Description"].isna().sum())
    valid = (df["Quantity"] > 0) & (df["UnitPrice"] > 0)
    rev = (df["Quantity"] * df["UnitPrice"]).where(valid, 0.0)
    out = []

    # 1. Tổng quan
    out += [
        _row("1. Tổng quan", "Toàn bộ dữ liệu", "Tổng số dòng giao dịch", n, n),
        _row("1. Tổng quan", "CustomerID", "Dòng thiếu CustomerID", n_miss, n),
        _row("1. Tổng quan", "CustomerID", "Dòng có CustomerID", n - n_miss, n, "Dùng cho mô hình"),
        _row("1. Tổng quan", "Description", "Dòng thiếu Description", n_desc, n),
        _row("1. Tổng quan", "Description", "Dòng thiếu Description và cũng thiếu CustomerID",
             int((miss & df["Description"].isna()).sum()), n_desc,
             "100% dòng thiếu Description đều thiếu CustomerID"),
        _row("1. Tổng quan", "Description", "Dòng thiếu Description có UnitPrice = 0",
             int((df["Description"].isna() & (df["UnitPrice"] == 0)).sum()), n_desc,
             "Là dòng điều chỉnh kho, không phải giao dịch bán"),
        _row("1. Tổng quan", "CustomerID", "Dòng thiếu CustomerID bị trùng lặp hoàn toàn",
             int(df[miss].duplicated().sum()), n_miss),
    ]

    # 2. Mức hóa đơn
    inv = df.groupby("InvoiceNo")["CustomerID"].agg(n="size", miss=lambda s: s.isna().sum(), uniq="nunique")
    k = len(inv)
    out += [
        _row("2. Mức hóa đơn", "Hóa đơn", "Tổng số hóa đơn", k, k),
        _row("2. Mức hóa đơn", "Hóa đơn", "Hóa đơn thiếu CustomerID toàn bộ dòng", int((inv["miss"] == inv["n"]).sum()), k),
        _row("2. Mức hóa đơn", "Hóa đơn", "Hóa đơn thiếu CustomerID một phần",
             int(((inv["miss"] > 0) & (inv["miss"] < inv["n"])).sum()), k,
             "= 0 nên không thể điền từ các dòng cùng hóa đơn"),
        _row("2. Mức hóa đơn", "Hóa đơn", "Hóa đơn có nhiều hơn 1 CustomerID", int((inv["uniq"] > 1).sum()), k),
    ]

    def breakdown(section, key, label):
        rows = []
        for name, g in df.groupby(key):
            gm = g["CustomerID"].isna()
            if section.startswith("5") and not gm.any():
                continue
            rows += [
                _row(section, name, "Dòng thiếu CustomerID", int(gm.sum()), len(g),
                     "100% thiếu" if gm.all() else ""),
                _row(section, name, "Hóa đơn thiếu CustomerID", int(g.loc[gm, "InvoiceNo"].nunique()),
                     int(g["InvoiceNo"].nunique())),
                _row(section, name, "Doanh thu của dòng thiếu CustomerID (chỉ dòng hợp lệ)",
                     round(float(rev[g.index][gm].sum()), 2), round(float(rev[g.index].sum()), 2)),
            ]
        return rows

    month = df["InvoiceDate"].dt.to_period("M").astype(str)
    itype = pd.Series("Bán hàng (số)", index=df.index)
    itype[df["InvoiceNo"].str.startswith("C")] = "Hóa đơn hủy (C)"
    itype[df["InvoiceNo"].str.startswith("A")] = "Điều chỉnh nợ xấu (A)"
    out += breakdown("3. Theo tháng", month, "Tháng")
    out += breakdown("4. Theo loại hóa đơn", itype, "Loại hóa đơn")
    out += breakdown("5. Theo quốc gia", df["Country"], "Quốc gia")
    n_ctry = df["Country"].nunique()
    out.append(_row("5. Theo quốc gia", "(tổng hợp)", "Số quốc gia không có dòng thiếu CustomerID",
                    n_ctry - int(df.loc[miss, "Country"].nunique()), n_ctry))

    # 6. Khả năng xác định khách hàng
    groups, same, covered, n_mi = _inference_test(df)
    adj_same, adj_total = _adjacent_same_customer(df)
    out += [
        _row("6. Kiểm tra xác định khách", "Cùng InvoiceNo", "Dòng thiếu có thể điền từ dòng cùng hóa đơn", 0, n_miss,
             "Không khả thi: hóa đơn thiếu toàn bộ dòng"),
        _row("6. Kiểm tra xác định khách", "Cùng (InvoiceDate + Country)",
             "Nhóm hóa đơn đã biết trùng thời điểm+quốc gia mà cùng 1 khách (độ chính xác)", same, groups,
             "Quá thấp -> không đáng tin"),
        _row("6. Kiểm tra xác định khách", "Cùng (InvoiceDate + Country)",
             "Hóa đơn thiếu có hóa đơn đã biết trùng thời điểm+quốc gia (độ phủ)", covered, n_mi, "Độ phủ thấp"),
        _row("6. Kiểm tra xác định khách", "Số hóa đơn liền kề",
             "Cặp hóa đơn liền kề cùng 1 khách", adj_same, adj_total, "Quá thấp -> không dùng được"),
        _row("6. Kiểm tra xác định khách", "Kết luận",
             "Không xác định được khách từ thông tin hiện có -> KHÔNG điền CustomerID", 1, 1,
             "Xử lý theo quy tắc R1-R6"),
    ]

    # 7. Kết quả theo quy tắc
    total_u = len(unidentified)
    for r, desc in RULE_DESCRIPTIONS.items():
        g = unidentified[unidentified["missing_reason"] == r]
        out.append(_row("7. Quy tắc xử lý", r, "Số dòng", len(g), total_u, desc))
        out.append(_row("7. Quy tắc xử lý", r, "Số hóa đơn", int(g["InvoiceNo"].nunique()),
                        int(unidentified["InvoiceNo"].nunique())))

    # 8. Mã sản phẩm thiếu nhiều nhất
    top = unidentified["StockCode"].value_counts().head(10)
    for code, c in top.items():
        d = df.loc[(df["StockCode"] == code) & df["Description"].notna(), "Description"]
        out.append(_row("8. Top mã sản phẩm thiếu CustomerID", code, "Số dòng thiếu CustomerID", int(c), total_u,
                        d.mode().iloc[0] if len(d) else "(thiếu mô tả)"))
    rep = pd.DataFrame(out, columns=COLS)
    for c in ("Số lượng", "Cơ sở (mẫu số)"):  # số nguyên hiển thị 135080 thay vì 135080.0
        rep[c] = pd.Series([int(v) if pd.notna(v) and float(v).is_integer() else v for v in rep[c]],
                           index=rep.index, dtype=object)
    return rep


# ----------------------------------------------------------------------------
def _load(path: str) -> pd.DataFrame:
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)  # chỉ đọc, không ghi lại
    return pd.read_csv(path, parse_dates=["InvoiceDate"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="Online_Retail.xlsx hoặc .csv (chỉ đọc)")
    ap.add_argument("--report", default="missing_customers_report.csv")
    ap.add_argument("--save-clean", help="(tuỳ chọn) lưu các dòng có CustomerID ra CSV")
    ap.add_argument("--save-unidentified", help="(tuỳ chọn) lưu các dòng thiếu CustomerID kèm lý do ra CSV")
    a = ap.parse_args()

    known, unid, report = handle_missing_customers(_load(a.input))
    report.to_csv(a.report, index=False, encoding="utf-8-sig")
    if a.save_clean:
        known.to_csv(a.save_clean, index=False)
    if a.save_unidentified:
        unid.to_csv(a.save_unidentified, index=False)
    print(f"known={len(known):,}  unidentified={len(unid):,}  -> {a.report}")
    print(unid["missing_reason"].value_counts().to_string())


if __name__ == "__main__":
    main()
