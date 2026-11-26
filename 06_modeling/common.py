# -*- coding: utf-8 -*-
"""
Tiện ích dùng chung cho các mô hình trong 06_modeling/.
Đảm bảo Decision Tree và SVM dùng chung tập đặc trưng và cùng 1 cách chia Train/Test.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT_DIR / "05_feature_engineering" / "customer_dataset.csv"
RESULTS_DIR = ROOT_DIR / "07_results"
CM_DIR = RESULTS_DIR / "confusion_matrix"
FIG_DIR = RESULTS_DIR / "figures"

FEATURE_COLS = [
    "Recency",
    "Frequency",
    "Monetary",
    "TotalQuantity",
    "UniqueProducts",
    "AverageOrderValue",
    "AverageQuantityPerInvoice",
    "CustomerTenureDays",
    "CancellationCount",
    "ReturnCount",
    "IsUK",
]
TARGET_COL = "Return"


def load_train_test(
    dataset_path: Path = DATASET_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
):
    df = pd.read_csv(dataset_path)
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].astype(int).copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def compute_metrics(y_true, y_pred, y_prob=None) -> dict:
    metrics = {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }
    if y_prob is not None:
        metrics["ROC_AUC"] = round(float(roc_auc_score(y_true, y_prob)), 4)
    return metrics


def save_confusion_matrix(y_true, y_pred, out_path: Path) -> pd.DataFrame:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_df = pd.DataFrame(
        cm,
        index=["Actual_0 (No Return)", "Actual_1 (Return)"],
        columns=["Pred_0 (No Return)", "Pred_1 (Return)"],
    )
    cm_df.to_csv(out_path, encoding="utf-8-sig")
    return cm_df

