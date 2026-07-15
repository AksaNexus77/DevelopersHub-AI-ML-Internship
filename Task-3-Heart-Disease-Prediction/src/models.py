"""
models.py

Trains and evaluates classification models (Logistic Regression and
Decision Tree) for heart disease risk prediction.

Author: DevelopersHub AI/ML Engineering Internship - Task 3
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
)


def train_logistic_regression(X_train_scaled, y_train, random_state: int = 42) -> LogisticRegression:
    """Train a Logistic Regression classifier on standardized features."""
    model = LogisticRegression(max_iter=1000, random_state=random_state)
    model.fit(X_train_scaled, y_train)
    return model


def train_decision_tree(X_train, y_train, random_state: int = 42) -> DecisionTreeClassifier:
    """Train a Decision Tree classifier (no scaling required)."""
    model = DecisionTreeClassifier(
        max_depth=4, min_samples_leaf=5, random_state=random_state
    )
    model.fit(X_train, y_train)
    return model


def evaluate_classifier(y_true, y_pred, y_proba, model_name: str) -> dict:
    """
    Compute accuracy, precision, recall, F1, and ROC-AUC for a classifier.
    """
    metrics = {
        "model": model_name,
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred), 4),
        "Recall": round(recall_score(y_true, y_pred), 4),
        "F1": round(f1_score(y_true, y_pred), 4),
        "ROC_AUC": round(roc_auc_score(y_true, y_proba), 4),
    }
    print(f"\n{model_name} performance:")
    for k, v in metrics.items():
        if k != "model":
            print(f"  {k}: {v}")
    return metrics


def run_model_comparison(X_train_scaled, X_test_scaled, X_train, X_test, y_train, y_test) -> dict:
    """
    Train Logistic Regression and Decision Tree, evaluate both, and
    return predictions, probabilities, metrics, and confusion matrices
    for each, plus the name of the best model (highest ROC-AUC).
    """
    results = {}

    # Logistic Regression (scaled features)
    lr_model = train_logistic_regression(X_train_scaled, y_train)
    lr_pred = lr_model.predict(X_test_scaled)
    lr_proba = lr_model.predict_proba(X_test_scaled)[:, 1]
    lr_metrics = evaluate_classifier(y_test, lr_pred, lr_proba, "Logistic Regression")
    results["logistic_regression"] = {
        "model": lr_model, "predictions": lr_pred, "probabilities": lr_proba,
        "metrics": lr_metrics, "confusion_matrix": confusion_matrix(y_test, lr_pred),
    }

    # Decision Tree (unscaled features)
    dt_model = train_decision_tree(X_train, y_train)
    dt_pred = dt_model.predict(X_test)
    dt_proba = dt_model.predict_proba(X_test)[:, 1]
    dt_metrics = evaluate_classifier(y_test, dt_pred, dt_proba, "Decision Tree")
    results["decision_tree"] = {
        "model": dt_model, "predictions": dt_pred, "probabilities": dt_proba,
        "metrics": dt_metrics, "confusion_matrix": confusion_matrix(y_test, dt_pred),
    }

    best_model = "logistic_regression" if lr_metrics["ROC_AUC"] >= dt_metrics["ROC_AUC"] else "decision_tree"
    results["best_model"] = best_model
    print(f"\nBest model (highest ROC-AUC): {best_model}")

    return results


def get_logistic_regression_importance(model: LogisticRegression, feature_names: list[str]) -> pd.Series:
    """Return absolute standardized Logistic Regression coefficients as a proxy for importance."""
    importance = pd.Series(np.abs(model.coef_[0]), index=feature_names)
    return importance.sort_values(ascending=False)


def get_decision_tree_importance(model: DecisionTreeClassifier, feature_names: list[str]) -> pd.Series:
    """Return Decision Tree feature importances sorted descending."""
    importance = pd.Series(model.feature_importances_, index=feature_names)
    return importance.sort_values(ascending=False)
