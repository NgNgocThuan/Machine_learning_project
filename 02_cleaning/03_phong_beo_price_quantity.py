import argparse
import os
import re

import numpy as np
import pandas as pd

PRODUCT_CODE_RE = re.compile(r"^\d{5}")
IQR_K_EXTREME = 3.0
IQR_K_HIGH = 1.5
PRICE_RATIO_HIGH = 10.0
PRICE_RATIO_LOW = 0.1
MIN_ROWS_PER_STOCK = 5
WINSOR_Q = 0.999

ACTION = {
    "NEGATIVE_PRICE": "Loại",
    "ZERO_QTY": "Loại",
    "STOCK_ADJUSTMENT": "Loại",
    "FREE_GIFT": "Loại (TotalSpent = 0)",
    "ZERO_PRICE_ENTRY": "Loại",
    "SPECIAL_CODE": "Loại",
    "CANCEL_RETURN": "Giữ, TotalSpent âm (bàn giao NV xử lý hoá đơn huỷ)",
    "NEG_QTY_OTHER": "Loại",
    "EXTREME_QTY": "Loại",
    "NORMAL_SALE": "Giữ",
}
DESCRIPTION = {
    "NEGATIVE_PRICE": "UnitPrice < 0 (bút toán 'Adjust bad debt')",
    "ZERO_QTY": "Quantity = 0",
    "STOCK_ADJUSTMENT": "UnitPrice = 0 và Quantity < 0: điều chỉnh kho (hỏng, mất, huỷ, kiểm kê)",
    "FREE_GIFT": "UnitPrice = 0, Quantity > 0, có CustomerID: hàng tặng khách",
    "ZERO_PRICE_ENTRY": "UnitPrice = 0, Quantity > 0, không CustomerID: lỗi nhập liệu / ghi chú nội bộ",
    "SPECIAL_CODE": "StockCode không phải sản phẩm (POST, DOT, M, AMAZONFEE, BANK CHARGES, ...)",
    "CANCEL_RETURN": "Hoá đơn 'C', Quantity < 0, UnitPrice > 0: hàng trả / huỷ",
    "NEG_QTY_OTHER": "Quantity < 0 nhưng không phải hoá đơn huỷ",
    "EXTREME_QTY": "|Quantity| vượt ngưỡng log-IQR (k=3) - gồm cả đơn mua và đơn huỷ tương ứng",
    "NORMAL_SALE": "Giao dịch bán hàng bình thường",
}
CATEGORY_ORDER = list(ACTION.keys())


def load_data(path: str) -> pd.DataFrame:
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, encoding="ISO-8859-1", parse_dates=["InvoiceDate"])
    return df


def is_special_code(stock_code: pd.Series) -> pd.Series:
    return ~stock_code.astype(str).str.match(PRODUCT_CODE_RE)


def is_cancel_invoice(invoice_no: pd.Series) -> pd.Series:
    return invoice_no.astype(str).str.upper().str.startswith("C")


_REASON_RULES = [
    ("Nợ xấu (bad debt)", r"bad debt"),
    ("Hư hỏng / huỷ bỏ", r"damag|dagam|broken|smash|crush|crack|wet|rust|mould|thrown|throw away|destroy|unsaleable|faulty|breakage"),
    ("Thất lạc / kiểm kê", r"missing|lost|can'?t find|found|check|count|stock|adjust|reverse|historic|not rcvd|put aside"),
    ("Kênh online (dotcom/amazon/ebay)", r"dotcom|amazon|ebay|website|online|mailout"),
    ("Sai mã / bán nhầm bộ", r"wrong|mix|code|coded|barcode|marked|sold as|sold in|sold with|set|credit|incorrect|sale error"),
    ("Mẫu / trưng bày / test", r"sample|display|showroom|test|manual|given away"),
]


def classify_zero_price_reason(description) -> str:
    if description is None or (isinstance(description, float) and np.isnan(description)):
        return "Không có mô tả"
    text = str(description).strip()
    if text.upper() == text and not text.startswith("?"):
        return "Tên sản phẩm bình thường (giá = 0)"
    low = text.lower()
    for label, pattern in _REASON_RULES:
        if re.search(pattern, low):
            return label
    return "Ghi chú khác"


def log_iqr_fence(values: pd.Series, k: float) -> float:
    v = values[values > 0]
    q1, q3 = np.percentile(np.log10(v), [25, 75])
    return float(10 ** (q3 + k * (q3 - q1)))


def summarize_nonpositive_price(df: pd.DataFrame) -> pd.DataFrame:
    bad = df[df["UnitPrice"] <= 0].copy()
    cust = bad["CustomerID"].notna()
    bad["Loai"] = np.select(
        [bad["UnitPrice"] < 0, bad["Quantity"] < 0, cust],
        ["Giá âm (bad debt)", "Điều chỉnh kho (Quantity < 0)", "Hàng tặng (có CustomerID)"],
        default="Lỗi nhập liệu / nội bộ (không CustomerID)",
    )
    bad["LyDo"] = bad["Description"].map(classify_zero_price_reason)
    out = (bad.groupby(["Loai", "LyDo"]).size().rename("SoDong").reset_index()
              .sort_values(["Loai", "SoDong"], ascending=[True, False]))
    out["TyLe_%"] = (out["SoDong"] / len(bad) * 100).round(2)
    return out.reset_index(drop=True)


def detect_price_quantity_anomalies(df: pd.DataFrame,
                                    k_extreme: float = IQR_K_EXTREME,
                                    k_high: float = IQR_K_HIGH):
    d = df.copy()
    q, p = d["Quantity"], d["UnitPrice"]
    cancel = is_cancel_invoice(d["InvoiceNo"])
    special = is_special_code(d["StockCode"])
    has_cust = d["CustomerID"].notna()

    base = (q > 0) & (p > 0) & ~special & ~cancel
    qty_extreme = log_iqr_fence(q[base], k_extreme)
    qty_high = log_iqr_fence(q[base], k_high)
    val_extreme = log_iqr_fence((q * p)[base], k_extreme)

    d["PQ_Category"] = np.select(
        [
            p < 0,
            q == 0,
            (p == 0) & (q < 0),
            (p == 0) & (q > 0) & has_cust,
            (p == 0) & (q > 0),
            special,
            q.abs() > qty_extreme,
            cancel & (q < 0),
            q < 0,
        ],
        ["NEGATIVE_PRICE", "ZERO_QTY", "STOCK_ADJUSTMENT", "FREE_GIFT", "ZERO_PRICE_ENTRY",
         "SPECIAL_CODE", "EXTREME_QTY", "CANCEL_RETURN", "NEG_QTY_OTHER"],
        default="NORMAL_SALE",
    )
    d["PQ_Action"] = d["PQ_Category"].map(ACTION)
    d["PQ_Reason"] = np.where(p <= 0, d["Description"].map(classify_zero_price_reason), "")

    kept_sale = d["PQ_Category"].isin(["NORMAL_SALE", "CANCEL_RETURN"])
    sale_rows = d["PQ_Category"] == "NORMAL_SALE"
    grp = d[sale_rows].groupby("StockCode")["UnitPrice"]
    med = grp.transform("median")
    cnt = grp.transform("size")
    ratio = (d.loc[sale_rows, "UnitPrice"] / med).where(cnt >= MIN_ROWS_PER_STOCK)

    d["FLAG_HIGH_QTY"] = False
    d["FLAG_PRICE_SUSPECT"] = False
    d["FLAG_HIGH_VALUE"] = False
    d.loc[sale_rows, "FLAG_HIGH_QTY"] = q[sale_rows] > qty_high
    d.loc[sale_rows, "FLAG_PRICE_SUSPECT"] = (ratio > PRICE_RATIO_HIGH) | (ratio < PRICE_RATIO_LOW)
    d.loc[kept_sale, "FLAG_HIGH_VALUE"] = (q * p).abs()[kept_sale] > val_extreme

    thresholds = {
        "qty_extreme": qty_extreme, "qty_high": qty_high, "value_extreme": val_extreme,
        "price_ratio_high": PRICE_RATIO_HIGH, "price_ratio_low": PRICE_RATIO_LOW,
        "k_extreme": k_extreme, "k_high": k_high,
    }
    return d, thresholds


def compute_total_spent(df: pd.DataFrame, winsor_q: float = WINSOR_Q) -> pd.DataFrame:
    d = df.copy()
    d["TotalSpent"] = (d["Quantity"] * d["UnitPrice"]).round(2)
    if "PQ_Category" in d.columns:
        d.loc[d["PQ_Category"] == "FREE_GIFT", "TotalSpent"] = 0.0
    pos = d.loc[d["TotalSpent"] > 0, "TotalSpent"]
    cap = float(pos.quantile(winsor_q)) if len(pos) else np.nan
    d["TotalSpent_capped"] = d["TotalSpent"].clip(upper=cap)
    d.attrs["spent_cap"] = cap
    return d


def clean_price_quantity(df: pd.DataFrame, drop_cancel: bool = False):
    annotated, thr = detect_price_quantity_anomalies(df)
    drop_cats = [c for c, a in ACTION.items() if a.startswith("Loại")]
    if drop_cancel:
        drop_cats.append("CANCEL_RETURN")
    remove_mask = annotated["PQ_Category"].isin(drop_cats)

    df_removed = annotated[remove_mask].copy()
    df_clean = compute_total_spent(annotated[~remove_mask])
    report = build_report(df, annotated, df_clean, thr, drop_cancel)
    return df_clean, df_removed, report


def _stats_rows(label, d, col):
    s = d[col]
    return [
        (f"Thống kê {col}", f"{label} - min", s.min()),
        (f"Thống kê {col}", f"{label} - trung vị", s.median()),
        (f"Thống kê {col}", f"{label} - trung bình", round(s.mean(), 4)),
        (f"Thống kê {col}", f"{label} - phân vị 99%", s.quantile(0.99)),
        (f"Thống kê {col}", f"{label} - max", s.max()),
        (f"Thống kê {col}", f"{label} - độ lệch chuẩn", round(s.std(), 4)),
    ]


def build_report(df_before, annotated, df_after, thr, drop_cancel=False) -> pd.DataFrame:
    n = len(df_before)
    rows = []

    def add(nhom, chi_tieu, gia_tri, ty_le=None, hanh_dong="", ghi_chu=""):
        rows.append({"Nhom": nhom, "ChiTieu": chi_tieu, "GiaTri": gia_tri,
                     "TyLe_%": ty_le, "HanhDong": hanh_dong, "GhiChu": ghi_chu})

    add("1. Tổng quan", "Số dòng trước xử lý", n)
    add("1. Tổng quan", "Số dòng sau xử lý", len(df_after), round(len(df_after) / n * 100, 2))
    add("1. Tổng quan", "Số dòng bị loại", n - len(df_after), round((n - len(df_after)) / n * 100, 2))
    add("1. Tổng quan", "UnitPrice = 0", int((df_before.UnitPrice == 0).sum()),
        round((df_before.UnitPrice == 0).mean() * 100, 3))
    add("1. Tổng quan", "UnitPrice < 0", int((df_before.UnitPrice < 0).sum()),
        round((df_before.UnitPrice < 0).mean() * 100, 3))
    add("1. Tổng quan", "Quantity < 0", int((df_before.Quantity < 0).sum()),
        round((df_before.Quantity < 0).mean() * 100, 3))

    vc = annotated["PQ_Category"].value_counts()
    for c in CATEGORY_ORDER:
        k = int(vc.get(c, 0))
        act = ACTION[c] + (" (đã loại do --drop-cancel)" if c == "CANCEL_RETURN" and drop_cancel else "")
        add("2. Phân loại", c, k, round(k / n * 100, 3), act, DESCRIPTION[c])

    for _, r in summarize_nonpositive_price(df_before).iterrows():
        add("3. UnitPrice <= 0", f"{r['Loai']} | {r['LyDo']}", int(r["SoDong"]), r["TyLe_%"])

    add("4. Ngưỡng", "Quantity cực đoan (log-IQR k=3)", round(thr["qty_extreme"], 1), None, "Loại nếu vượt")
    add("4. Ngưỡng", "Quantity cao (log-IQR k=1.5)", round(thr["qty_high"], 1), None, "Cảnh báo")
    add("4. Ngưỡng", "TotalSpent cao (log-IQR k=3)", round(thr["value_extreme"], 1), None, "Cảnh báo")
    add("4. Ngưỡng", "Tỷ lệ giá/ trung vị StockCode (trên)", thr["price_ratio_high"], None, "Cảnh báo")
    add("4. Ngưỡng", "Tỷ lệ giá/ trung vị StockCode (dưới)", thr["price_ratio_low"], None, "Cảnh báo")
    add("4. Ngưỡng", "TotalSpent_capped (phân vị 99.9%)", round(df_after.attrs.get("spent_cap", np.nan), 2),
        None, "Winsorize")
    for flag, desc in [("FLAG_HIGH_QTY", "Số lượng lớn (khách sỉ)"),
                       ("FLAG_PRICE_SUSPECT", "Đơn giá lệch xa giá thường của mã"),
                       ("FLAG_HIGH_VALUE", "Giá trị đơn dòng quá lớn")]:
        k = int(df_after[flag].sum())
        add("5. Cờ cảnh báo (giữ lại)", flag, k, round(k / len(df_after) * 100, 3), "Chỉ đánh dấu", desc)

    for col in ["Quantity", "UnitPrice"]:
        for r in _stats_rows("Trước", df_before, col) + _stats_rows("Sau", df_after, col):
            add("6. Trước/Sau", f"{r[0]} | {r[1]}", r[2])
    add("6. Trước/Sau", "TotalSpent sau xử lý | tổng", round(df_after["TotalSpent"].sum(), 2))
    add("6. Trước/Sau", "TotalSpent sau xử lý | max", round(df_after["TotalSpent"].max(), 2))
    add("6. Trước/Sau", "TotalSpent_capped | max", round(df_after["TotalSpent_capped"].max(), 2))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Xử lý Quantity / UnitPrice bất thường - Online Retail")
    ap.add_argument("--input", required=True, help="Online_Retail.xlsx hoặc .csv")
    ap.add_argument("--outdir", default=".", help="Thư mục xuất kết quả")
    ap.add_argument("--drop-cancel", action="store_true", help="Loại luôn hoá đơn huỷ (C...)")
    ap.add_argument("--save-clean", action="store_true", help="Lưu thêm file dữ liệu sạch và dòng bị loại")
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    df = load_data(a.input)
    df_clean, df_removed, report = clean_price_quantity(df, drop_cancel=a.drop_cancel)

    report.to_csv(os.path.join(a.outdir, "price_quantity_report.csv"), index=False, encoding="utf-8-sig")
    if a.save_clean:
        df_clean.to_csv(os.path.join(a.outdir, "price_quantity_clean.csv"), index=False, encoding="utf-8-sig")
        df_removed.to_csv(os.path.join(a.outdir, "price_quantity_removed.csv"), index=False, encoding="utf-8-sig")
    print(f"Trước: {len(df):,} dòng | Sau: {len(df_clean):,} dòng | Loại: {len(df_removed):,} dòng")
    print(report[report.Nhom == "2. Phân loại"][["ChiTieu", "GiaTri", "HanhDong"]].to_string(index=False))


if __name__ == "__main__":
    main()
