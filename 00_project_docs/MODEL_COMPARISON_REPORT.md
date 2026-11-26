# BÁO CÁO ĐÁNH GIÁ & SO SÁNH MÔ HÌNH (PHASE 4–5)

## 1. Thiết lập bài toán & Dữ liệu
- **Dữ liệu sạch (`04_processed/cleaned_transactions.csv`):** `399.655` dòng (`391.151` bán hợp lệ + `8.504` hủy đơn), `4.361` khách hàng, `21.781` hóa đơn (đã loại `5.268` exact duplicate extras, `135.037` thiếu CustomerID, `1.911` non-product StockCode, `34` UnitPrice=0, `4` extreme quantity).
- **Chống Data Leakage (`05_feature_engineering/customer_features.py`):**
  - **History Period:** `2010-12-01` → `2011-09-30 23:59:59` (tính toàn bộ `11` đặc trưng đầu vào).
  - **Prediction Period:** `2011-10-01` → `2011-12-09 12:50:00` (chỉ dùng để gán nhãn `Return = 0/1`).
  - **Số mẫu:** `3.612` khách hàng (`Return = 1`: `1.837` [50,86%], `Return = 0`: `1.775` [49,14%] — cân bằng tốt).
- **Chia Train/Test:** `80% / 20%` (`2.889` train / `723` test), `stratify=y`, `random_state=42`, dùng chung giữa Decision Tree và SVM.

---

## 2. Kết quả trên tập Test

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | Train F1 | Overfit Gap (F1) |
|---|---|---|---|---|---|---|---|
| **Decision Tree** | 0.6777 | 0.6979 | **0.6467** | 0.6714 | 0.7400 | 0.7036 | +0.0322 |
| **SVM (`StandardScaler + SVC`)** | **0.7054** | **0.7460** | 0.6386 | **0.6881** | **0.7554** | 0.6839 | **-0.0042** |

### Siêu tham số tối ưu (5-fold GridSearchCV theo F1)
- **Decision Tree:** `max_depth=6`, `min_samples_leaf=20`, `min_samples_split=2`, `class_weight='balanced'`.
- **SVM:** `kernel='rbf'`, `C=10.0`, `gamma='scale'`, `class_weight=None`.

---

## 3. Phân tích chuyên sâu (theo Mục XXIII README.md)

1. **Mô hình nào tốt hơn tổng thể?**
   - **SVM** vượt trội hơn về **Accuracy (0.7054 vs 0.6777)**, **Precision (0.7460 vs 0.6979)**, **F1-score (0.6881 vs 0.6714)** và **ROC-AUC (0.7554 vs 0.7400)**.
2. **Recall & Precision:**
   - **Decision Tree** nhỉnh hơn nhẹ về **Recall** (`0.6467` vs `0.6386`, bắt được thêm 3 khách hàng quay lại: `238` vs `235` TP), nhưng có nhiều False Positive hơn (`103` vs `80` FP).
   - **SVM** có **Precision** cao hơn rõ rệt (`0.7460`), phù hợp nếu chi phí gửi ưu đãi/chiến dịch giữ chân khách hàng cao và cần nhắm đúng đối tượng.
3. **Độ ổn định & Overfitting:**
   - **SVM** rất ổn định (`Train F1 = 0.6839`, `Test F1 = 0.6881`, chênh lệch `-0.0042` — không bị overfit).
   - **Decision Tree** sau khi giới hạn `max_depth=6, min_samples_leaf=20` kiểm soát overfit khá tốt (`gap = +0.0322`), nhưng vẫn nhạy với ranh giới chia trục hơn RBF kernel.
4. **Feature Importance (từ Decision Tree):**
   - `Frequency` (**0.5886**) là yếu tố quyết định mạnh nhất — khách hàng đã mua nhiều lần trong quá khứ có xác suất quay lại cao nhất.
   - Tiếp theo là `UniqueProducts` (**0.0975**), `Recency` (**0.0965**), `Monetary` (**0.0634**), `CustomerTenureDays` (**0.0499**).
   - `IsUK` và `ReturnCount` có importance `0.0000` trong cây tối ưu.
5. **Kết luận:**
   - **SVM** là lựa chọn tốt hơn về hiệu năng tổng thể (`F1`, `ROC-AUC`, độ ổn định).
   - **Decision Tree** đóng vai trò bổ trợ quan trọng về **khả năng giải thích** (xem luật quyết định tại `07_results/figures/decision_tree_rules.txt` và tầm quan trọng đặc trưng tại `07_results/figures/decision_tree_feature_importance.csv`).

