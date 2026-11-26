# MASTER CONTEXT DỰ ÁN MACHINE LEARNING – ONLINE RETAIL

Bạn là AI hỗ trợ nhóm sinh viên thực hiện đồ án môn Nhập môn Học máy. Hãy đọc toàn bộ nội dung này trước khi phân tích code hoặc đưa ra thay đổi.

---

# I. THÔNG TIN TỔNG QUAN DỰ ÁN

## 1. Tên đề tài

**Xây dựng mô hình học máy kết hợp Decision Tree và Support Vector Machine (SVM) để dự đoán khả năng khách hàng quay lại mua hàng dựa trên lịch sử giao dịch.**

Tên tiếng Anh có thể dùng:

**Building a Machine Learning Model Combining Decision Tree and Support Vector Machine (SVM) to Predict Customer Repeat Purchase Based on Transaction History.**

## 2. Bối cảnh bài toán

Nhóm sử dụng dữ liệu giao dịch của một cửa hàng bán lẻ trực tuyến để xây dựng mô hình dự đoán:

> Một khách hàng đã từng mua hàng có khả năng quay lại mua hàng trong một khoảng thời gian tiếp theo hay không?

Bài toán cuối cùng là **classification**, với nhãn dự kiến:

- `Return = 1`: khách hàng quay lại mua hàng.
- `Return = 0`: khách hàng không quay lại mua hàng.

Mô hình bắt buộc sử dụng ít nhất 2 thuật toán:

1. **Decision Tree**
2. **Support Vector Machine (SVM)**

Không được chỉ tập trung vào Accuracy. Giảng viên quan tâm đến toàn bộ quá trình:

**Data Analysis → Data Cleaning → Preprocessing → Feature Engineering → Feature Selection/Preparation → Model Development → Evaluation → Comparison**

---

# II. DATASET

## 1. Dataset sử dụng

Nguồn:

**UCI Online Retail Dataset**

File:

`Online Retail.xlsx`

## 2. Kích thước dữ liệu ban đầu

- 541.909 dòng
- 8 cột

Các cột:

```text
InvoiceNo
StockCode
Description
Quantity
InvoiceDate
UnitPrice
CustomerID
Country
```

## 3. Một số thống kê quan trọng đã kiểm tra

- Missing `CustomerID`: **135.080 dòng**
- Missing `Description`: **1.454 dòng**
- `Quantity < 0`: **10.624 dòng**
- `UnitPrice = 0`: **2.515 dòng**
- `UnitPrice < 0`: **2 dòng**
- Cancellation/Return: **9.288 dòng**
- Exact duplicate extras: **5.268 dòng**
- Exact duplicate groups: **4.879 nhóm**
- Rows thuộc duplicate groups: **10.147 dòng**
- Customers có CustomerID: **4.372**
- InvoiceNo khác nhau: **25.900**
- Countries: **38**

Đây là dữ liệu giao dịch ở mức **transaction-level**, chưa phải dữ liệu ở mức customer-level.

---

# III. MỤC TIÊU CUỐI CÙNG CỦA PROJECT

Project phải đi qua các giai đoạn sau:

```text
Online Retail.xlsx
        ↓
Data Analysis
        ↓
Data Cleaning
        ↓
Preprocessing
        ↓
Cleaned Transactions
        ↓
Customer-level Aggregation
        ↓
Feature Engineering
        ↓
Define Return Label
        ↓
Train/Test
        ↓
Decision Tree
        ↓
SVM
        ↓
Evaluation
        ↓
Comparison
        ↓
Kết luận
```

Không được bỏ qua giai đoạn preprocessing hoặc feature engineering để đi thẳng vào model.

---

# IV. PHÂN CÔNG 5 THÀNH VIÊN

## Thành viên 1 – Phúc

### Phụ trách

**Missing CustomerID / Missing Values**

### Mục tiêu

Kiểm tra:
- CustomerID bị thiếu.
- Description bị thiếu.
- Khả năng suy ra CustomerID từ các thông tin khác.
- Phân biệt khách hàng xác định được và khách hàng vãng lai.

### Kết quả

Có:

**135.080 dòng thiếu CustomerID**, chiếm khoảng **24,93%**.

Có:

**406.829 dòng có CustomerID**.

Có:

**3.710 hóa đơn thiếu CustomerID toàn bộ các dòng**.

Không có hóa đơn bị thiếu CustomerID chỉ một phần.

Đã kiểm tra khả năng suy CustomerID:

- Cùng `InvoiceNo`: không thể suy ra.
- `InvoiceDate + Country`: độ chính xác chỉ khoảng **11,6%**, không đủ tin cậy.
- Hóa đơn liền kề: độ chính xác thấp, không dùng.

### Quyết định

**Không tự động điền CustomerID.**

Dòng bán hợp lệ nhưng thiếu CustomerID được xem là:

**Anonymous Sale / khách vãng lai**

và không đưa vào mô hình ở cấp khách hàng.

Có khoảng:

**131.452 dòng anonymous sale hợp lệ**

được giữ riêng.

### Code

```text
handle_missing_customers-1 (1).py
```

### Các rule hiện có

```text
R1_ADJUSTMENT_INVOICE
R2_MISSING_DESCRIPTION
R3_CANCELLED
R4_NON_PRODUCT_CODE
R5_INVALID_VALUE
R6_ANONYMOUS_SALE
```

### Lưu ý rất quan trọng

File `known` của Phúc:

> không đồng nghĩa với dữ liệu sạch cuối cùng.

Nó chỉ có nghĩa là:

> dòng có CustomerID.

Những dòng này vẫn có thể là:
- duplicate
- cancellation
- invalid price
- special StockCode
- extreme quantity

---

# V. THÀNH VIÊN 2 – QUÂN

## Phụ trách

**Cancellation / Return**

### Mục tiêu

Phân biệt:
- mua hàng bình thường
- hàng trả/hủy
- điều chỉnh kho/lỗi

### Quy tắc

Hóa đơn bắt đầu bằng `C` và Quantity < 0:

```text
Huy_Don_Hoan_Tra
```

Quantity < 0 nhưng InvoiceNo không bắt đầu bằng C:

```text
Dieu_Chinh_Kho
```

Quantity > 0:

```text
Mua_Hang_Hop_Le
```

### Kết quả

- 9.288 dòng hủy/hoàn trả.
- 3.836 hóa đơn hủy.
- 8.905 dòng có CustomerID.
- 383 dòng thiếu CustomerID.
- 3.189 dòng có thể đối chiếu được với đơn gốc theo quy tắc hiện tại.
- 1.336 dòng Quantity âm nhưng không phải hóa đơn C được phân loại là điều chỉnh kho/lỗi.
- 531.285 dòng là giao dịch mua hợp lệ.

### Quyết định

Hóa đơn hủy/hoàn trả:

**không nhất thiết xóa ngay**, vì có thể cần giữ để tính doanh thu ròng hoặc các feature liên quan.

Điều chỉnh kho/lỗi:

**đề xuất loại khỏi giao dịch khách hàng.**

### Code

```text
xu_ly_huy_don.py
```

---

# VI. THÀNH VIÊN 3 – PHONG BÉO

## Phụ trách

**Quantity / UnitPrice / TotalSpent / Outlier**

### Mục tiêu

Phát hiện:
- giá âm
- giá bằng 0
- quantity = 0
- quantity âm
- quantity cực đoan
- giá trị giao dịch cực lớn
- giá bất thường theo StockCode

### Các nhóm hiện tại

```text
NEGATIVE_PRICE
ZERO_QTY
STOCK_ADJUSTMENT
FREE_GIFT
ZERO_PRICE_ENTRY
SPECIAL_CODE
EXTREME_QTY
CANCEL_RETURN
NEG_QTY_OTHER
NORMAL_SALE
```

### Kết quả

- UnitPrice = 0: **2.515**
- UnitPrice < 0: **2**
- Quantity < 0: **10.624**
- Module này loại 5.484 dòng theo quy tắc của chính module.

### TotalSpent

Được tính:

```text
TotalSpent = Quantity × UnitPrice
```

Có thêm:

```text
TotalSpent_capped
```

để winsorize các giá trị quá lớn.

### Cờ cảnh báo

- `FLAG_HIGH_QTY`: 637
- `FLAG_PRICE_SUSPECT`: 446
- `FLAG_HIGH_VALUE`: 134

### Ngưỡng hiện tại

- Quantity cực đoan khoảng **14.641**
- Quantity cao khoảng **401,3**
- TotalSpent cao khoảng **1.738,2**
- Winsorize TotalSpent tại percentile **99,9%**

### Code

```text
price_quantity_cleaning.py
```

---

# VII. THÀNH VIÊN 4 – PHONG GẦY

## Phụ trách

**Special StockCode**

### Mục tiêu

Phân biệt:

- sản phẩm thật
- phí vận chuyển
- phí dịch vụ
- chiết khấu
- voucher
- hàng mẫu
- điều chỉnh kế toán

### Nhóm mã

```text
SAN_PHAM
SAN_PHAM_NGOAI_MAU
PHI_VAN_CHUYEN
PHI_DICH_VU
CHIET_KHAU
DIEU_CHINH_THU_CONG
HANG_MAU
VOUCHER
```

### Các mã thường loại

```text
POST
DOT
M
C2
D
S
BANK CHARGES
AMAZONFEE
CRUK
B
GIFT_0001_10
GIFT_0001_20
GIFT_0001_30
GIFT_0001_40
GIFT_0001_50
```

### Một số mã ngoài mẫu nhưng được xác định là sản phẩm thật

```text
PADS
DCGS...
```

### Code

```text
xu_ly_ma_dac_biet.py
```

---

# VIII. THÀNH VIÊN 5 – THUẬN

## Phụ trách

**Duplicate + Consistency**

### Code ban đầu

```text
analyze_duplicate.py
```

Code ban đầu:
- tạo RowID
- xác định duplicate bằng toàn bộ 8 cột gốc
- lấy toàn bộ dòng thuộc nhóm duplicate
- xuất báo cáo

### Code đã nâng cấp

```text
analyze_duplicate_consistency.py
```

### Exact Duplicate

Một dòng được xem là exact duplicate khi:

> toàn bộ 8 thuộc tính gốc giống nhau.

Không sử dụng RowID làm khóa duplicate.

### Kết quả

- 4.879 nhóm duplicate
- 10.147 dòng thuộc nhóm duplicate
- 5.268 bản sao dư
- 4.808 nhóm pure exact duplicate
- 71 nhóm có vấn đề khác

Duplicate có giao với:
- Missing CustomerID: 85 dòng
- Cancellation: 69 dòng
- Invalid Price: 10 dòng
- Special Code: 8 dòng

### Nguyên tắc

Exact duplicate:

> là duplicate về mặt dữ liệu.

Không được tự động phát biểu:

> “đây chắc chắn là giao dịch sai”.

Vì dataset không có source-line ID hoặc log hệ thống để chứng minh tuyệt đối.

### Quy tắc

Giữ một dòng đại diện:

```text
KEEP_AS_DUPLICATE_REPRESENTATIVE
```

Các bản sao dư:

```text
REMOVE_AS_EXACT_DUPLICATE_EXTRA
```

Nếu nhóm duplicate đồng thời có lỗi khác, áp dụng thêm rule nghiệp vụ tương ứng.

---

# IX. NHỮNG GÌ NHÓM ĐÃ HOÀN THÀNH

## Đã hoàn thành phần Data Analysis

Đã kiểm tra:

- missing values
- CustomerID
- Description
- cancellation
- return
- negative quantity
- zero price
- negative price
- special StockCode
- outlier Quantity
- outlier price
- TotalSpent
- exact duplicate
- duplicate consistency

## Đã hoàn thành phần thiết kế rule preprocessing

Mỗi thành viên đã có:
- code riêng
- report CSV
- rule xử lý
- số liệu trước/sau

## Đã hoàn thành Duplicate + Consistency nâng cao

Có:
- DuplicateGroupID
- RepeatCount
- RowID
- MissingCustomer
- Cancellation
- InvalidPrice
- SpecialCode
- ExtremeQuantity
- ConsistencyReason
- FinalDecision
- RowDecision

---

# X. NHỮNG VIỆC CHƯA ĐƯỢC LÀM

## 1. Chưa có dataset sạch cuối cùng

Hiện tại:

**chưa được coi là đã có `cleaned_transactions.csv` chính thức.**

Không được lấy file của bất kỳ thành viên nào làm dataset cuối.

Lý do:

Các module có thể xử lý cùng một transaction.

Ví dụ:

Một dòng có thể đồng thời:

```text
Duplicate
+
Cancellation
+
Missing CustomerID
```

Nếu cộng số dòng bị loại của từng module sẽ bị double-count.

---

# XI. CÁC XUNG ĐỘT RULE CẦN GIẢI QUYẾT

## 1. PADS

Phong gầy:

```text
PADS → sản phẩm → GIỮ
```

Nhưng code của Phúc có `PADS` trong danh sách non-product.

Phải thống nhất một quy tắc.

## 2. DCGS...

Phong gầy:

```text
DCGS... → sản phẩm thật → GIỮ
```

Trong khi logic Price/Quantity dựa trên mã bắt đầu bằng 5 chữ số có thể coi chúng là special code.

Phải thống nhất.

## 3. Cancellation + SpecialCode

Một transaction có thể vừa:
- InvoiceNo bắt đầu C
- Quantity âm
- StockCode đặc biệt

Phải xác định rule ưu tiên.

## 4. Missing Customer + Cancellation

Một dòng có thể vừa:
- thiếu CustomerID
- là cancellation

Không được xử lý độc lập rồi loại hai lần.

## 5. Duplicate + lỗi khác

Một dòng duplicate có thể đồng thời:
- cancellation
- missing customer
- invalid price
- special code

Phải chỉ có một quyết định cuối cùng.

---

# XII. CÁCH XỬ LÝ ĐÚNG TIẾP THEO

KHÔNG nên:

```text
Phúc output
→ Quân output
→ Phong béo output
→ Phong gầy output
→ Thuận output
```

vì như vậy rất dễ double-count và mất traceability.

Nên:

```text
                    Online Retail.xlsx
                           ↓
                      Tạo RowID
                           ↓
              ┌───────────────────────────┐
              │ 5 module cùng đọc file gốc│
              └───────────────────────────┘
                 ↓        ↓       ↓
              Missing  Cancel  Price...
                 ↓        ↓       ↓
              Special  Duplicate
                 ↓
            Merge các flags
                 ↓
          Final Cleaning Rules
                 ↓
        cleaned_transactions.csv
```

---

# XIII. PIPELINE DATA CLEANING CUỐI CÙNG

Cần tạo:

```text
main.py
```

`main.py` phải:

1. Đọc file gốc.
2. Tạo RowID.
3. Chạy 5 module.
4. Thu tất cả các flags.
5. Không double-count.
6. Xác định `FinalDecision`.
7. Xác định `FinalReason`.
8. Xuất dữ liệu sạch.
9. Xuất báo cáo before/after.
10. Xuất thống kê số dòng bị loại theo từng nguyên nhân.

Output chính:

```text
04_processed/cleaned_transactions.csv
```

---

# XIV. DATASET SAU KHI CLEANING

Sau khi có:

```text
cleaned_transactions.csv
```

cần kiểm tra:

- còn duplicate hay không
- còn CustomerID thiếu hay không
- còn transaction không hợp lệ hay không
- còn special code bị loại nhầm hay không
- số khách hàng
- số hóa đơn
- số sản phẩm
- tổng doanh thu
- phân phối Quantity
- phân phối UnitPrice

Phải có bảng:

```text
Metric | Before | After
```

---

# XV. SAU CLEANING: CHUYỂN SANG CUSTOMER-LEVEL

Dataset ban đầu là:

```text
transaction-level
```

Nhưng mô hình cần dự đoán ở mức:

```text
customer-level
```

Vì vậy cần aggregate theo:

```text
CustomerID
```

Mỗi khách hàng cuối cùng nên có một dòng.

Ví dụ:

```text
CustomerID
Recency
Frequency
Monetary
TotalQuantity
UniqueProducts
AverageOrderValue
NumberOfInvoices
Return
```

---

# XVI. FEATURE ENGINEERING

## 1. Recency

Số ngày từ lần mua gần nhất đến mốc quan sát.

Ý tưởng:

```text
Recency = ReferenceDate - LastPurchaseDate
```

Recency thấp thường nghĩa là khách mới mua gần đây.

## 2. Frequency

Số lần/hóa đơn mua hàng.

Ví dụ:

```text
Frequency = số InvoiceNo hợp lệ
```

## 3. Monetary

Tổng giá trị chi tiêu.

```text
Monetary = tổng TotalSpent hợp lệ
```

## 4. Các feature bổ sung

Có thể xem xét:

```text
TotalQuantity
UniqueProducts
AverageOrderValue
NumberOfInvoices
AverageQuantityPerInvoice
CancellationCount
ReturnCount
Country
```

Không đưa tất cả feature vào một cách máy móc.

Phải kiểm tra feature nào có ý nghĩa và có thể gây leakage.

---

# XVII. ĐỊNH NGHĨA NHÃN RETURN

Đây là phần chưa chốt và rất quan trọng.

Không được tự tiện random label.

Nên chia dữ liệu theo thời gian.

Ví dụ ý tưởng:

```text
History Period
        ↓
dùng tạo feature
        ↓
Prediction Period
        ↓
kiểm tra khách có mua lại không
```

Ví dụ:

```text
01/12/2010 – 30/09/2011
```

là history.

```text
01/10/2011 – 09/12/2011
```

là future/prediction.

Nếu khách hàng mua trong history:

```text
Return = 1
```

nếu khách tiếp tục mua trong prediction period.

Nếu không:

```text
Return = 0
```

Mốc thời gian thực tế phải được nhóm kiểm tra và thống nhất dựa trên phân phối InvoiceDate.

---

# XVIII. DATA LEAKAGE

Đây là điểm bắt buộc phải chú ý.

Không được tạo feature bằng dữ liệu của prediction period rồi dùng feature đó để dự đoán Return của chính prediction period.

Ví dụ không được:

```text
Frequency = toàn bộ thời gian
Return = mua trong thời gian cuối
```

vì Frequency khi đó đã chứa thông tin tương lai.

Phải:

```text
Feature = history period
Label = prediction period
```

---

# XIX. CHIA TRAIN / TEST

Sau khi tạo bảng customer-level:

```text
CustomerID | features | Return
```

cần:
- train set
- validation nếu cần
- test set

Nếu dùng random split thì cần kiểm tra class distribution.

Có thể dùng stratification nếu phù hợp.

Nếu nhóm muốn nhấn mạnh bản chất dự đoán theo thời gian, có thể sử dụng temporal split thay vì random split.

---

# XX. MODEL 1 – DECISION TREE

Bắt buộc sử dụng:

**Decision Tree Classifier**

Mục tiêu:
- dự đoán Return 0/1
- có khả năng giải thích
- quan sát feature importance
- phân tích decision rules

Cần thử kiểm soát overfitting bằng những tham số như:
- max_depth
- min_samples_split
- min_samples_leaf

Không cần dùng tất cả parameter nếu không cần.

Kết quả cần có:

```text
Accuracy
Precision
Recall
F1-score
Confusion Matrix
Feature Importance
```

---

# XXI. MODEL 2 – SUPPORT VECTOR MACHINE

Bắt buộc sử dụng:

**Support Vector Machine / SVC**

SVM thường nhạy với scale của feature.

Do đó cần:

```text
Feature Scaling
```

ví dụ:

```text
StandardScaler
```

Nhóm có thể thử kernel phù hợp, chẳng hạn:
- linear
- RBF

nhưng không được thử tùy tiện quá nhiều mà không giải thích.

Kết quả cần có:

```text
Accuracy
Precision
Recall
F1-score
Confusion Matrix
```

---

# XXII. XỬ LÝ CLASS IMBALANCE

Trước khi train phải kiểm tra:

```text
Return = 0
Return = 1
```

có bị mất cân bằng hay không.

Không nên chỉ nhìn Accuracy.

Nếu class imbalance lớn, cần xem:
- Precision
- Recall
- F1
- Confusion Matrix

Có thể cân nhắc:
- `class_weight`
- stratified split

nhưng phải dựa trên số liệu thực tế.

---

# XXIII. ĐÁNH GIÁ HAI MÔ HÌNH

Cuối cùng phải có bảng:

```text
Model           Accuracy    Precision    Recall    F1
Decision Tree      ?           ?           ?       ?
SVM                ?           ?           ?       ?
```

Sau đó phân tích:

- Model nào tốt hơn?
- Model nào Recall tốt hơn?
- Model nào F1 tốt hơn?
- Model nào ổn định hơn?
- Vì sao?
- Feature nào quan trọng?
- Có overfitting không?

Không được chỉ kết luận:

> “Model A tốt hơn vì Accuracy cao hơn.”

---

# XXIV. CẤU TRÚC FOLDER ĐỀ XUẤT

```text
OnlineRetail_Project/
│
├── README.md
│
├── 00_project_docs/
│   ├── RULES_TO_FINALIZE.md
│   └── FILE_MANIFEST.txt
│
├── 01_data/
│   └── raw/
│       └── Online Retail.xlsx
│
├── 02_cleaning/
│   ├── 01_phuc_missing_customers.py
│   ├── 02_quan_cancellation.py
│   ├── 03_phong_beo_price_quantity.py
│   ├── 04_phong_gay_special_stockcode.py
│   └── 05_thuan_duplicate_consistency.py
│
├── 03_reports/
│   ├── missing_customers_report.csv
│   ├── cancellation_report.csv
│   ├── price_quantity_report.csv
│   ├── special_stockcode_report.csv
│   ├── duplicate_consistency_report.csv
│   ├── duplicate_consistency_report_enhanced.csv
│   └── duplicate_group_summary.csv
│
├── 04_processed/
│   └── cleaned_transactions.csv
│
├── 05_feature_engineering/
│   ├── customer_features.py
│   └── customer_dataset.csv
│
├── 06_modeling/
│   ├── decision_tree/
│   │   └── decision_tree.py
│   │
│   └── svm/
│       └── svm.py
│
└── 07_results/
    ├── evaluation_results.csv
    ├── confusion_matrix/
    └── figures/
```

---

# XXV. CÁC FILE HIỆN ĐÃ CÓ

## Code

```text
handle_missing_customers-1 (1).py
xu_ly_huy_don.py
price_quantity_cleaning.py
xu_ly_ma_dac_biet.py
analyze_duplicate_consistency.py
```

## Reports

```text
missing_customers_report.csv
cancellation_report.csv
price_quantity_report.csv
special_stockcode_report.csv
duplicate_consistency_report.csv
duplicate_consistency_report_enhanced.csv
duplicate_group_summary.csv
```

## Dataset

```text
Online Retail.xlsx
```

---

# XXVI. TRẠNG THÁI DỰ ÁN HIỆN TẠI

## ĐÃ XONG

### Data Analysis
- [x] Dataset exploration
- [x] Missing values
- [x] CustomerID analysis
- [x] Cancellation analysis
- [x] Quantity analysis
- [x] UnitPrice analysis
- [x] Special StockCode analysis
- [x] Duplicate analysis
- [x] Duplicate consistency

### Preprocessing design
- [x] 5 module riêng
- [x] Report CSV
- [x] Rule ban đầu
- [x] Duplicate + Consistency nâng cao

## CHƯA XONG

- [ ] Chốt rule cuối
- [ ] Sửa xung đột giữa các module
- [ ] Viết `main.py`
- [ ] Tạo `cleaned_transactions.csv`
- [ ] Kiểm tra dữ liệu sạch cuối
- [ ] Customer-level aggregation
- [ ] Feature engineering hoàn chỉnh
- [ ] Xác định History Period
- [ ] Xác định Prediction Period
- [ ] Tạo Return label
- [ ] Train/Test
- [ ] Decision Tree
- [ ] SVM
- [ ] Hyperparameter tuning phù hợp
- [ ] Evaluation
- [ ] Confusion Matrix
- [ ] So sánh hai model
- [ ] Viết báo cáo
- [ ] Chuẩn bị slide

---

# XXVII. YÊU CẦU AI KHI TIẾP TỤC LÀM DỰ ÁN

Khi AI được cung cấp folder project:

## Không được làm ngay
- không tự ý sửa 5 code
- không tự ý tạo cleaned dataset
- không tự ý đổi thuật toán
- không tự ý đổi định nghĩa Return
- không tự ý loại dữ liệu chỉ vì thấy giá trị âm/0

## Phải làm theo thứ tự

### Phase 1 – Audit

Đọc:

```text
README.md
↓
02_cleaning/*
↓
03_reports/*
```

Sau đó:

1. Đối chiếu code và report.
2. Tìm rule trùng nhau.
3. Tìm rule mâu thuẫn.
4. Xác định các loại dữ liệu overlap.
5. Đưa ra bảng rule cuối.

### Phase 2 – Final preprocessing

Sau khi rule được thống nhất:

1. Viết `main.py`.
2. Luôn đọc file gốc.
3. Tạo RowID.
4. Chạy các module.
5. Merge các flags.
6. Tạo `FinalDecision`.
7. Tạo `FinalReason`.
8. Tạo cleaned dataset.
9. Xuất báo cáo before/after.

### Phase 3 – Customer-level

1. Aggregate theo CustomerID.
2. Tạo RFM.
3. Tạo feature bổ sung.
4. Chọn history period.
5. Chọn prediction period.
6. Tạo Return.

### Phase 4 – Machine Learning

1. Chuẩn bị X/y.
2. Kiểm tra class imbalance.
3. Train/test.
4. Decision Tree.
5. SVM.
6. Scale feature cho SVM.
7. Evaluate.
8. Compare.

### Phase 5 – Báo cáo

Báo cáo cần giải thích:

```text
Problem
↓
Dataset
↓
Data Analysis
↓
Data Cleaning
↓
Feature Engineering
↓
Label Definition
↓
Decision Tree
↓
SVM
↓
Evaluation
↓
Comparison
↓
Conclusion
```

AI phải ưu tiên **tính nhất quán, khả năng truy vết dữ liệu và khả năng giải thích**, không được chỉ tối ưu Accuracy.

---

# XXVIII. MỤC TIÊU CUỐI CÙNG

Đầu ra cuối cùng của project phải là:

```text
Online Retail.xlsx
        ↓
Cleaned Transactions
        ↓
Customer-level Dataset
        ↓
Return Prediction Dataset
        ↓
Decision Tree
        +
SVM
        ↓
Evaluation
        ↓
Comparison
        ↓
Kết luận về khả năng dự đoán khách hàng quay lại mua hàng
```

Đây là toàn bộ hướng đi của dự án. Bất kỳ AI nào tiếp tục làm việc với project phải xem đây là context chính và không tự ý thay đổi mục tiêu đề tài.