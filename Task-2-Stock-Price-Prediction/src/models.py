"""
models.py

Trains and evaluates regression models (Linear Regression and Random
Forest) for next-day stock closing-price prediction.

Author: DevelopersHub AI/ML Engineering Internship - Task 2
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def train_linear_regression(X_train, y_train) -> tuple:
    """
    Train a Linear Regression model on standardized features.

    Returns
    -------
    tuple
        (fitted_model, fitted_scaler)
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    return model, scaler


def train_random_forest(X_train, y_train, n_estimators: int = 300, random_state: int = 42) -> RandomForestRegressor:
    """
    Train a Random Forest Regressor. Tree-based models do not require
    feature scaling.
    """
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=8,
        min_samples_leaf=3,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(y_true, y_pred, model_name: str) -> dict:
    """
    Compute MAE, RMSE, R2, and MAPE for a set of predictions.
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    metrics = {
        "model": model_name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "MAPE_%": round(mape, 4),
    }
    print(f"\n{model_name} performance:")
    for k, v in metrics.items():
        if k != "model":
            print(f"  {k}: {v}")
    return metrics


def run_model_comparison(X_train, X_test, y_train, y_test) -> dict:
    """
    Train both Linear Regression and Random Forest, evaluate each on the
    held-out test set, and return predictions + metrics for both plus
    the name of the best-performing model (lowest RMSE).

    Returns
    -------
    dict
        {
          "linear_regression": {"model", "scaler", "predictions", "metrics"},
          "random_forest": {"model", "predictions", "metrics"},
          "best_model": str,
        }
    """
    results = {}

    # Linear Regression
    lr_model, lr_scaler = train_linear_regression(X_train, y_train)
    X_test_scaled = lr_scaler.transform(X_test)
    lr_preds = lr_model.predict(X_test_scaled)
    lr_metrics = evaluate_model(y_test, lr_preds, "Linear Regression")
    results["linear_regression"] = {
        "model": lr_model, "scaler": lr_scaler,
        "predictions": lr_preds, "metrics": lr_metrics,
    }

    # Random Forest
    rf_model = train_random_forest(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_metrics = evaluate_model(y_test, rf_preds, "Random Forest")
    results["random_forest"] = {
        "model": rf_model,
        "predictions": rf_preds, "metrics": rf_metrics,
    }

    best_model = "random_forest" if rf_metrics["RMSE"] < lr_metrics["RMSE"] else "linear_regression"
    results["best_model"] = best_model
    print(f"\nBest model (lowest RMSE): {best_model}")

    return results


def get_feature_importance(rf_model: RandomForestRegressor, feature_names: list[str]) -> pd.Series:
    """Return Random Forest feature importances sorted descending."""
    importance = pd.Series(rf_model.feature_importances_, index=feature_names)
    return importance.sort_values(ascending=False)
