"""
preprocessing.py

Data cleaning, feature/target separation, and train/test splitting for
the Heart Disease classification task.

Author: DevelopersHub AI/ML Engineering Internship - Task 3
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]
TARGET_COLUMN = "target"


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the dataset: drop duplicate rows and handle any missing values
    via median imputation (numeric) — the classic UCI Heart Disease
    dataset itself has no missing values once loaded correctly, but this
    keeps the pipeline robust for any real-world messier variant.
    """
    data = df.copy()
    data = data.drop_duplicates()

    if data.isnull().sum().sum() > 0:
        for col in data.columns:
            if data[col].isnull().any():
                data[col] = data[col].fillna(data[col].median())

    return data.reset_index(drop=True)


def split_and_scale(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Split into train/test sets (stratified on target to preserve class
    balance) and standardize features using a scaler fit only on the
    training set (to avoid data leakage).

    Returns
    -------
    tuple
        X_train_scaled, X_test_scaled, y_train, y_test, scaler,
        X_train (unscaled, for tree-based models / interpretability),
        X_test (unscaled)
    """
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X_train, X_test
