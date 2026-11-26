# -*- coding: utf-8 -*-
"""
Chạy huấn luyện, đánh giá và so sánh Decision Tree vs. Support Vector Machine (SVM).
Xuất kết quả ra 07_results/evaluation_results.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

MODELING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODELING_DIR / "decision_tree"))
sys.path.insert(0, str(MODELING_DIR / "svm"))
sys.path.insert(0, str(MODELING_DIR))

from common import RESULTS_DIR  # noqa: E402
from decision_tree import train_and_evaluate as run_dt  # noqa: E402
from svm import train_and_evaluate as run_svm  # noqa: E402


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dt_res = run_dt()
    print()
    svm_res = run_svm()

    comp_df = pd.DataFrame([dt_res, svm_res])
    out_path = RESULTS_DIR / "evaluation_results.csv"
    comp_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("\n=== SO SÁNH HAI MÔ HÌNH (TEST SET) ===")
    display_cols = ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "Train_F1", "Overfit_Gap_F1"]
    print(comp_df[display_cols].to_string(index=False))
    print(f"\nĐã lưu kết quả tại: {out_path}")


if __name__ == "__main__":
    main()

