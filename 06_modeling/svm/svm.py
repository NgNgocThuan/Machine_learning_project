# -*- coding: utf-8 -*-
"""
Model 2: Support Vector Machine (SVC + StandardScaler) dự đoán khách hàng quay lại (Return = 0/1).
"""

from __future__ import annotations

import sys
from pathlib import Path

from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import (  # noqa: E402
    CM_DIR,
    compute_metrics,
    load_train_test,
    save_confusion_matrix,
)


def train_and_evaluate() -> dict:
    X_train, X_test, y_train, y_test = load_train_test()

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(random_state=42)),
    ])

    param_grid = [
        {
            "svc__kernel": ["linear"],
            "svc__C": [0.1, 1.0, 10.0],
            "svc__class_weight": [None, "balanced"],
        },
        {
            "svc__kernel": ["rbf"],
            "svc__C": [0.1, 1.0, 10.0],
            "svc__gamma": ["scale", "auto"],
            "svc__class_weight": [None, "balanced"],
        },
    ]

    grid = GridSearchCV(
        pipe,
        param_grid=param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    train_pred = best_model.predict(X_train)
    test_pred = best_model.predict(X_test)
    test_scores = best_model.decision_function(X_test)

    train_metrics = compute_metrics(y_train, train_pred)
    test_metrics = compute_metrics(y_test, test_pred, test_scores)

    cm_df = save_confusion_matrix(y_test, test_pred, CM_DIR / "svm_cm.csv")

    print("=== MODEL 2: SUPPORT VECTOR MACHINE (SVM) ===")
    print("Best Params:", grid.best_params_)
    print("Train Metrics:", train_metrics)
    print("Test  Metrics:", test_metrics)
    print("\nConfusion Matrix (Test):")
    print(cm_df)

    return {
        "Model": "SVM (StandardScaler + SVC)",
        **test_metrics,
        "Train_F1": train_metrics["F1"],
        "Overfit_Gap_F1": round(train_metrics["F1"] - test_metrics["F1"], 4),
        "BestParams": str(grid.best_params_),
    }


if __name__ == "__main__":
    train_and_evaluate()

