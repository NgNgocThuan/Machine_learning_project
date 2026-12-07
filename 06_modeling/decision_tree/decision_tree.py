# -*- coding: utf-8 -*-
"""
Model 1: Decision Tree Classifier dự đoán khả năng khách hàng quay lại mua hàng (Return = 0/1).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier, export_text

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import (  # noqa: E402
    CM_DIR,
    FIG_DIR,
    FEATURE_COLS,
    compute_metrics,
    load_train_test,
    save_confusion_matrix,
)


def train_and_evaluate() -> dict:
    X_train, X_test, y_train, y_test = load_train_test()

    param_grid = {
        "max_depth": [3, 4, 5, 6, 8, 10],
        "min_samples_split": [2, 10, 20, 40],
        "min_samples_leaf": [1, 5, 10, 20],
        "class_weight": [None, "balanced"],
    }

    grid = GridSearchCV(
        DecisionTreeClassifier(criterion="entropy", random_state=42),
        param_grid=param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    # Đánh giá trên Train & Test để kiểm tra overfitting
    train_pred = best_model.predict(X_train)
    test_pred = best_model.predict(X_test)
    test_prob = best_model.predict_proba(X_test)[:, 1]

    train_metrics = compute_metrics(y_train, train_pred)
    test_metrics = compute_metrics(y_test, test_pred, test_prob)

    # Lưu Confusion Matrix
    cm_df = save_confusion_matrix(y_test, test_pred, CM_DIR / "decision_tree_cm.csv")

    # Lưu Feature Importance
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fi_df = pd.DataFrame({
        "Feature": FEATURE_COLS,
        "Importance": best_model.feature_importances_.round(4),
    }).sort_values("Importance", ascending=False).reset_index(drop=True)
    fi_df.to_csv(FIG_DIR / "decision_tree_feature_importance.csv", index=False, encoding="utf-8-sig")

    # Lưu Decision Rules (tối đa depth=3 để dễ đọc trong báo cáo)
    rules_txt = export_text(best_model, feature_names=FEATURE_COLS, max_depth=3)
    (FIG_DIR / "decision_tree_rules.txt").write_text(rules_txt, encoding="utf-8")

    print("=== MODEL 1: DECISION TREE ===")
    print("Best Params:", grid.best_params_)
    print("Train Metrics:", train_metrics)
    print("Test  Metrics:", test_metrics)
    print("\nConfusion Matrix (Test):")
    print(cm_df)
    print("\nFeature Importance:")
    print(fi_df.to_string(index=False))

    return {
        "Model": "Decision Tree",
        **test_metrics,
        "Train_F1": train_metrics["F1"],
        "Overfit_Gap_F1": round(train_metrics["F1"] - test_metrics["F1"], 4),
        "BestParams": str(grid.best_params_),
    }


if __name__ == "__main__":
    train_and_evaluate()

