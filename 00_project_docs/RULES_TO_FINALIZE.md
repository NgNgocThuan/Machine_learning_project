# PHASE 1 AUDIT – ĐỐI CHIẾU RULE & XỬ LÝ XUNG ĐỘT (RULES TO FINALIZE)

Tài liệu này tổng hợp kết quả **Phase 1 – Audit** theo đúng yêu cầu trong `README.md` (Mục XI, XII, XXVII): đối chiếu 5 module trong `02_cleaning/` và 7 báo cáo trong `03_reports/` trên dữ liệu gốc `01_data/raw/Online Retail.xlsx` (**541.909 dòng**, khoảng thời gian `2010-12-01 08:26:00` → `2011-12-09 12:50:00`).

> **Nguyên tắc:** Chưa sửa 5 file code thành viên và chưa tạo `cleaned_transactions.csv` cho đến khi chốt bảng rule cuối ở Mục 5.

---

## 1. Đối chiếu Code vs. Report của 5 thành viên

| Thành viên | Script (`02_cleaning/`) | Report (`03_reports/`) | Tổng dòng vào | Kết quả khớp report |
|---|---|---|---|---|
| 1. Phúc | `01_phuc_missing_customers.py` | `missing_customers_report.csv` | 541.909 | Khớp: `known = 406.829`, `unidentified = 135.080` (R1: 3, R2: 1.454, R3: 383, R4: 769, R5: 1.019, R6: 131.452) |
| 2. Quân | `02_quan_cancellation.py` | `cancellation_report.csv` | 541.909 | Khớp: `Mua_Hang_Hop_Le = 531.285`, `Huy_Don_Hoan_Tra = 9.288`, `Dieu_Chinh_Kho = 1.336` |
| 3. Phong béo | `03_phong_beo_price_quantity.py` | `price_quantity_report.csv` | 541.909 | Khớp: `clean = 536.425`, `removed = 5.484` (kể cả `FREE_GIFT = 40` bị loại khỏi `df_clean` vì action bắt đầu bằng `"Loại"`) |
| 4. Phong gầy | `04_phong_gay_special_stockcode.py` | `special_stockcode_report.csv` | 541.909 | Khớp: `LaSanPham = 538.963` (`SAN_PHAM`: 538.914, `SAN_PHAM_NGOAI_MAU`: 49), `Non-product = 2.946`, `KHONG_XAC_DINH = 0` |
| 5. Thuận | `05_thuan_duplicate_consistency.py` | `duplicate_consistency_report_enhanced.csv`, `duplicate_group_summary.csv` | 541.909 | Khớp: `4.879` nhóm, `10.147` dòng trong nhóm, `5.268` bản sao dư (`4.808` nhóm pure, `71` nhóm có cờ khác) |

---

## 2. Các rule trùng nhau giữa các module

1. **Missing `CustomerID`:** Module 1 xử lý chính; Module 3 dùng để tách `FREE_GIFT` (có CustomerID) và `ZERO_PRICE_ENTRY` (không CustomerID); Module 5 gắn cờ `MissingCustomer`.
2. **Hóa đơn hủy (`InvoiceNo` bắt đầu bằng `C`, `Quantity < 0`):**
   - Module 1: `R3_CANCELLED` (`383` dòng thiếu `CustomerID`).
   - Module 2: `Huy_Don_Hoan_Tra` (`9.288` dòng, giữ lại để tính doanh thu ròng).
   - Module 3: `CANCEL_RETURN` (`8.702` dòng — đã trừ `584` dòng `SPECIAL_CODE` và `2` dòng `EXTREME_QTY`).
   - Module 5: gắn cờ `Cancellation`.
3. **Điều chỉnh kho (`Quantity < 0`, không bắt đầu bằng `C`):**
   - Module 2: `Dieu_Chinh_Kho` (`1.336` dòng, đề xuất loại).
   - Module 3: `STOCK_ADJUSTMENT` (`1.336` dòng, toàn bộ có `UnitPrice = 0` và thiếu `CustomerID`).
   - Module 5: gắn cờ `NegativeQtyNonCancellation`.
4. **StockCode đặc biệt:** Được kiểm tra ở Module 1 (`NON_PRODUCT_CODES`), Module 3 (`^\d{5}`), Module 4 (regex + từ điển chi tiết), và Module 5 (đồng bộ theo Module 4).

---

## 3. Các xung đột rule cần chốt

| # | Vấn đề | Xung đột hiện tại | Số liệu thực tế trên dữ liệu gốc | Đề xuất chốt |
|---|---|---|---|---|
| 1 | **`PADS`** | Module 1 (`NON_PRODUCT_CODES`) và Module 3 (`!^\d{5}`) coi là non-product; Module 4 & 5 giữ là `SAN_PHAM_NGOAI_MAU`. | **4 dòng** (đều có `CustomerID`, `Quantity = 1`, 3 dòng `UnitPrice = 0.001`, 1 dòng `UnitPrice = 0.000`). | Thống nhất theo Module 4: **`PADS` là sản phẩm thật (`SAN_PHAM_NGOAI_MAU`)**. Dòng `UnitPrice = 0.0` xử lý theo rule `UnitPrice <= 0` / `FREE_GIFT`. |
| 2 | **`DCGS...`** | Module 3 (`!^\d{5}`) coi là `SPECIAL_CODE`; Module 4 & 5 giữ là `SAN_PHAM_NGOAI_MAU`. | **45 dòng** (`16` mã `DCGS*`). **100% (45/45) thiếu `CustomerID`**. | Thống nhất theo Module 4: **`DCGS*` là `SAN_PHAM_NGOAI_MAU`**. Tuy nhiên khi lọc cho mô hình customer-level (`CustomerID` hợp lệ), cả 45 dòng tự động tách sang tập `Anonymous/Unidentified`. |
| 3 | **Thứ tự ưu tiên `Cancellation` vs `SpecialCode`** | Một giao dịch vừa là hóa đơn `C` (`Quantity < 0`), vừa có `StockCode` đặc biệt (VD: `POST`, `M`, `D`, `AMAZONFEE`, `BANK CHARGES`, `CRUK`, `S`, `C2`, `DOT`). | **584 dòng** vừa `Cancellation` vừa là non-product theo Module 4. | **Ưu tiên loại `Non-Product StockCode` trước `Cancellation`**, vì phí dịch vụ/vận chuyển/chiết khấu/mẫu không phải hành vi mua-trả sản phẩm của khách hàng. |
| 4 | **`Missing CustomerID` + `Cancellation` / `Duplicate` / `InvalidPrice`** | Nếu cộng dồn số dòng loại từ từng module sẽ bị **double-count**. | `Cancellation & MissingCustomer`: **383**; `Cancellation & DuplicateExtra`: **37**; `Cancellation & ExtremeQty`: **2**; `Known & DuplicateExtra`: **5.225**. | Chạy song song 5 module trên cùng file gốc có `RowID`, gộp toàn bộ flags về 1 bảng, chỉ ra **1 `FinalDecision`** và **1 `FinalReason` chính** cho mỗi `RowID`. |
| 5 | **`FREE_GIFT` (`UnitPrice = 0`, `Quantity > 0`, có `CustomerID`)** | Module 3 ghi chú `TotalSpent = 0` nhưng `PQ_Action = "Loại (TotalSpent = 0)"` nên `clean_price_quantity()` đã loại khỏi `df_clean`. | **40 dòng** có `CustomerID` và `UnitPrice = 0` (trong đó có 1 dòng `PADS` giá `0.0`). | Chốt rõ: **Loại khỏi giao dịch tính chi tiêu/tần suất mua** (hoặc giữ với `TotalSpent = 0`? Khuyến nghị: **Loại** để nhất quán với `UnitPrice > 0`, tránh tính đơn 0 đồng thành 1 lần mua). |
| 6 | **Giữ hay loại `CANCEL_RETURN` trong `cleaned_transactions.csv`** | Module 2 & 3 giữ `CANCEL_RETURN` với `TotalSpent < 0` để tính doanh thu ròng & feature `CancellationCount`/`ReturnCount`. | Trong tập có `CustomerID`: **8.905** dòng hủy tổng cộng; sau khi trừ non-product, duplicate, extreme qty còn **8.504** dòng `CANCEL_RETURN` hợp lệ. | **Giữ lại trong `cleaned_transactions.csv` với cờ `IsCancellation = True`** (như Module 2 & 3). Khi tính feature ở Phase 3, tách rõ: giao dịch mua dương (`TotalSpent > 0`) vs. giao dịch hủy (`TotalSpent < 0`). |

---

## 4. Thống kê giao thoa (Overlap) trên tập có `CustomerID` (406.829 dòng)

- Tổng số dòng gốc: **541.909**
- Thiếu `CustomerID`: **135.080** (không dùng cho mô hình customer-level; trong đó `131.452` là `R6_ANONYMOUS_SALE`)
- Có `CustomerID`: **406.829**
  - Bản sao dư (`Exact Duplicate Extra`): **5.225**
  - Non-product StockCode (theo Module 4): **1.916** (theo Module 3 là `1.920` do tính thêm 4 dòng `PADS`)
  - `UnitPrice <= 0` (`FREE_GIFT` / giá 0): **40**
  - `Extreme Quantity` (`|Quantity| > 14.641`): **4** (2 đơn mua `74.215`, `80.995` và 2 đơn hủy tương ứng)
  - `Quantity < 0` không phải hóa đơn `C`: **0**
  - Hóa đơn hủy `C` (`Quantity < 0`): **8.905** (có giao thoa với các cờ trên)
- **Ước tính tập sạch sau gộp (không double-count):**
  - **Bao gồm `CANCEL_RETURN` hợp lệ:** **399.655 dòng** | **4.361 khách hàng** | **21.781 hóa đơn**
  - **Chỉ giao dịch mua hợp lệ (`Quantity > 0`, `UnitPrice > 0`):** **391.151 dòng** | **4.333 khách hàng** | **18.400 hóa đơn**

---

## 5. Đề xuất Bảng Rule Cuối (Chờ xác nhận trước khi viết `main.py`)

Thứ tự ưu tiên đánh giá trên từng `RowID` (mỗi dòng chỉ nhận **1 `FinalReason` chính** theo bậc ưu tiên từ trên xuống, nhưng vẫn lưu đầy đủ các cờ boolean để truy vết):

| Thứ tự | Điều kiện | `FinalReason` | `FinalDecision` | Ghi chú |
|---|---|---|---|---|
| 1 | `IsExactDuplicateExtra` (trùng cả 8 cột gốc, không phải `RowID` nhỏ nhất) | `REMOVE_EXACT_DUPLICATE_EXTRA` | `REMOVE` | Giữ 1 dòng đại diện có `RowID` nhỏ nhất |
| 2 | `CustomerID` bị thiếu (`NaN`) | `REMOVE_MISSING_CUSTOMER_ID` | `REMOVE` | Bao gồm `R1..R6`; `R6_ANONYMOUS_SALE` lưu riêng nếu cần |
| 3 | `InvoiceNo` bắt đầu bằng `A` | `REMOVE_ADJUSTMENT_INVOICE` | `REMOVE` | Bút toán điều chỉnh nợ xấu |
| 4 | `StockCode` không phải sản phẩm (theo từ điển + regex Module 4) | `REMOVE_NON_PRODUCT_CODE` | `REMOVE` | Loại `POST`, `DOT`, `M`, `C2`, `D`, `S`, `BANK CHARGES`, `AMAZONFEE`, `CRUK`, `B`, `GIFT_*`; giữ `PADS`, `DCGS*` |
| 5 | `UnitPrice < 0` hoặc `Quantity == 0` | `REMOVE_INVALID_PRICE_OR_ZERO_QTY` | `REMOVE` | Lỗi dữ liệu / bút toán âm giá |
| 6 | `Quantity < 0` và `InvoiceNo` không bắt đầu bằng `C` | `REMOVE_STOCK_ADJUSTMENT` | `REMOVE` | Điều chỉnh kho / hỏng / mất |
| 7 | `UnitPrice == 0` (`Quantity > 0`) | `REMOVE_ZERO_PRICE` | `REMOVE` | Hàng tặng / lỗi nhập giá 0 (`FREE_GIFT`) |
| 8 | `\|Quantity\| > log-IQR(k=3)` | `REMOVE_EXTREME_QUANTITY` | `REMOVE` | Đơn cực đoan (`74.215`, `80.995` và cặp hủy) |
| 9 | `InvoiceNo` bắt đầu bằng `C` và `Quantity < 0` | `KEEP_CANCEL_RETURN` | `KEEP` | Giữ kèm cờ `IsCancellation = True`, `TotalSpent < 0` |
| 10 | Còn lại (`Quantity > 0`, `UnitPrice > 0`) | `KEEP_NORMAL_SALE` | `KEEP` | Giao dịch bán hàng hợp lệ (`TotalSpent > 0`) |

